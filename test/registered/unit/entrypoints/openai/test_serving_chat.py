"""
Unit-tests for OpenAIServingChat -- rewritten to use only the std-lib 'unittest'.
Run with either:
    python tests/test_serving_chat_unit.py -v
or
    python -m unittest discover -s tests -p "test_*unit.py" -v
"""

from sglang.test.test_utils import CustomTestCase, enter_override, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import asyncio
import copy
import gc
import itertools
import json
import re
import unittest
import uuid
from http import HTTPStatus
from typing import Optional
from unittest.mock import Mock, patch

import xgrammar as xgr
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from jsonschema import Draft202012Validator, SchemaError
from tokenizers import Tokenizer as BackendTokenizer
from tokenizers import models as tokenizer_models
from tokenizers import pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.utils.chat_template_utils import _compile_jinja_template
from xgrammar import Grammar
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.entrypoints.openai.chat_encoding import resolve_chat_encoding_spec
from sglang.srt.entrypoints.openai.chat_encoding_adapters import NativePrompt
from sglang.srt.entrypoints.openai.kimi_k3_wire import (
    GENERATION_STUB_TOKENS,
    KimiK3ChatWire,
)
from sglang.srt.entrypoints.openai.parallel_prompt_encode import encode_prompt_segments
from sglang.srt.entrypoints.openai.protocol import (
    STREAM_DELTA_CONTEXT,
    ChatCompletionRequest,
    ChatCompletionResponse,
    DeltaMessage,
    Function,
    FunctionResponse,
    MessageProcessingResult,
    StreamOptions,
    Tool,
    ToolCall,
    ToolChoice,
    ToolChoiceFuncName,
)
from sglang.srt.entrypoints.openai.serving_chat import (
    OpenAIServingChat,
    normalize_tool_content,
)
from sglang.srt.entrypoints.openai.sse_utils import build_sse_content
from sglang.srt.environ import envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.kimik3_format import (
    ARGUMENT_CLOSE,
    CALL_CLOSE,
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    THINK_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
)
from sglang.srt.function_call.kimik3_structural_tag import (
    get_kimik3_json_response_structural_tag,
    get_kimik3_structural_tag,
)
from sglang.srt.function_call.utils import check_tool_parameters_schema
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.parser.jinja_template_utils import (
    jinja_template_may_reorder_tool_results,
)
from sglang.srt.parser.python_chat_template import GLM53, install_python_chat_template
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.parser.response_template import (
    GRAMMAR_AFTER_REASONING,
    GRAMMAR_AT_ANSWER,
    GRAMMAR_FROM_START,
    ResponseTemplateReasoningDetector,
    ResponseTemplateToolDetector,
)
from sglang.srt.parser.template_detection import (
    ReasoningToggleConfig,
    detect_reasoning_pattern,
)
from sglang.srt.parser.template_manager import TemplateManager
from sglang.srt.runtime_context import get_context, get_disagg, publish, reset_context
from sglang.srt.sampling.sampling_params import (
    ANSWER_FRAME_OFF,
    REQUEST_REASONING_END_TOKEN_IDS_KEY,
    get_request_answer_frame,
    get_request_conditional_token_ban,
    get_request_reasoning_in_grammar,
    get_request_reasoning_open,
    get_request_stop_token_sequences,
    get_request_tool_calls_start,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_or_create_event_loop
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kimi_k3_tool_schema_utils import (
    patch_passthrough_walle_if_uninstalled,
    run_on_tool_schema_loop,
    walle_installed,
)

register_cpu_ci(est_time=122, suite="base-a-test-cpu")

_CHAT_ENCODING_SPECS = (
    "dsv41",
    "dsv4",
    "dsv32",
    "inkling",
    "inkling2",
    "kimi_k3",
    "ergo",
    "ernie5_5",
)

_RESPONSE_TEMPLATE = {
    "start_anchor": "<assistant>",
    "fields": {
        "content": {"content": "text"},
        "tool_calls": {
            "open_pattern": r"<call:(?P<name>\w+)>",
            "close": "</call>",
            "content": "json",
            "repeats": True,
            "transform": {
                "type": "function",
                "function": {
                    "name": "{name}",
                    "arguments": "{content}",
                },
            },
        },
    },
}
# Every field is delimited, so the template gives no field to text outside them.
_DELIMITED_RESPONSE_TEMPLATE = {
    "start_anchor": "<assistant>",
    "fields": {
        "thinking": {"open": "<think>", "close": "</think>"},
        "content": {"open": "<answer>", "close": "</answer>"},
        "tool_calls": _RESPONSE_TEMPLATE["fields"]["tool_calls"],
    },
}
_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
        },
    },
}


def _make_k3_test_chat(tokenizer_manager, template_manager):
    """Exercise the serving logic independently of the Walle startup check."""
    with patch("sglang.srt.entrypoints.openai.serving_chat.check_walle_installed"):
        return OpenAIServingChat(tokenizer_manager, template_manager)


def _spec_result(index):
    return {
        "text": f"choice-{index}",
        "meta_info": {
            "id": "chatcmpl-spec-test",
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "cached_tokens": 0,
            "finish_reason": {"type": "stop"},
            "weight_version": "default",
            "spec_accept_rate": 0.5,
            "spec_accept_length": 2.0,
            "spec_cap_length": index + 1.0,
            "spec_block_accept_length": index + 0.5,
            "spec_num_correct_drafts": 1,
            "spec_num_proposed_drafts": 2,
            "spec_verify_ct": 1,
            "spec_correct_drafts_histogram": [0, 1],
            "spec_cap_lens_histogram": [index, 1],
        },
        "index": index,
    }


_TOOL_RESULT_REORDER_TEMPLATE = """
{%- for assistant in messages
    if assistant.role == 'assistant' and assistant.tool_calls -%}
    {%- for tool_call in assistant.tool_calls -%}
        {%- for result in messages
            if result.role == 'tool' and result.tool_call_id == tool_call.id -%}
            {%- for part in result.content -%}
                {%- if part.type == 'text' -%}
                    {{- part.text -}}
                {%- else -%}
                    {{- '<' + part.type + '>' -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endfor -%}
    {%- endfor -%}
{%- endfor -%}
"""


def _use_chat_encoding(chat: OpenAIServingChat, spec: Optional[str]) -> None:
    chat.chat_encoding_spec = spec
    chat._encoding_adapter = chat._build_chat_encoding_adapter()


class _MockTokenizerManager:
    """Minimal mock that satisfies OpenAIServingChat."""

    def __init__(self):
        self.mm_processor = None
        self.process_request_preprocessor = None
        self.model_config = Mock(is_multimodal=False, vocab_size=32000)
        self.server_args = Mock(
            model_path="deepseek-ai/DeepSeek-V4-Flash",
            revision=None,
            enable_cache_report=False,
            tool_call_parser="hermes",
            reasoning_parser=None,
            stream_response_default_include_usage=False,
            default_chat_template_kwargs=None,
            return_input_ids=False,
            return_output_ids=False,
            incremental_streaming_output=False,
            grammar_backend="xgrammar",
        )
        self.model_path = self.server_args.model_path
        # The manager tracks the served name itself; a weight update rewrites it.
        self.served_model_name = "test-model"
        # Stands in for the context's resolved leaves: an override replaces the
        # field's one live value, the seed stays on server_args.
        self._config_overrides = {}

        # Mock hf_config for _resolve_chat_encoding_spec check
        mock_hf_config = Mock()
        mock_hf_config.architectures = ["LlamaForCausalLM"]
        mock_hf_config.to_dict.return_value = {}
        self.model_config.hf_config = mock_hf_config

        self.chat_template_name: Optional[str] = "llama-3"

        # tokenizer stub
        self.tokenizer = Mock()
        self.tokenizer.encode.return_value = [1, 2, 3, 4, 5]
        self.tokenizer.decode.return_value = "Test response"
        self.tokenizer.chat_template = None
        self.tokenizer.bos_token_id = 1

        # async generator stub for generate_request
        async def _mock_generate():
            yield {
                "text": "Test response",
                "meta_info": {
                    "id": f"chatcmpl-{uuid.uuid4()}",
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "cached_tokens": 0,
                    "weight_version": "test-version",
                    "finish_reason": {"type": "stop", "matched": None},
                    "output_token_logprobs": [(0.1, 1, "Test"), (0.2, 2, "response")],
                    "output_top_logprobs": None,
                },
                "index": 0,
            }

        self.generate_request = Mock(return_value=_mock_generate())
        self.create_abort_task = Mock()
        self.request_logger = Mock(log_requests=False, log_requests_level=0)

    async def run_in_request_preprocessor(self, func, *args, **kwargs):
        return func(*args, **kwargs)

    def config_value(self, name: str):
        """The value in effect for one config field."""
        if name in self._config_overrides:
            return self._config_overrides[name]
        return getattr(self.server_args, name)


class _MockTemplateManager:
    """Minimal mock for TemplateManager."""

    def __init__(self):
        self.chat_template_name: Optional[str] = "llama-3"
        self.jinja_template_content_format: Optional[str] = None
        self.completion_template_name: Optional[str] = None
        self.reasoning_config = None
        self.force_reasoning = False
        self.jinja_template_may_reorder_tool_results = False
        self.python_chat_template = None


class TestChatTemplateCache(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", default_chat_template_kwargs=None),
            role="tokenizer",
        )
        self.tokenizer_manager = _MockTokenizerManager()
        self.chat = OpenAIServingChat(
            self.tokenizer_manager,
            _MockTemplateManager(),
        )
        self.tokenizer_manager.tokenizer.apply_chat_template.return_value = "rendered"
        self.tokenizer_manager.tokenizer.encode.return_value = [11, 12]
        self.tokenizer_manager.tokenizer.decode.return_value = "decoded"
        self.tokenizer_manager.tokenizer.reset_mock()

    def _render(self, **overrides):
        kwargs = {
            "messages": [{"role": "user", "content": "same text prefix"}],
            "tools": None,
            "template_kwargs": {"enable_thinking": False},
            "encode_kwargs": {"add_special_tokens": False},
            "use_cache": True,
        }
        kwargs.update(overrides)
        return self.chat._render_and_encode_chat_template(**kwargs)

    def test_cache_hit_reuses_render_encode_and_returns_an_owned_id_list(self):
        first = self._render()
        first[0].append(99)
        second = self._render()

        self.assertEqual(second, ([11, 12], "decoded"))
        self.tokenizer_manager.tokenizer.apply_chat_template.assert_called_once()
        self.tokenizer_manager.tokenizer.encode.assert_called_once()
        self.tokenizer_manager.tokenizer.decode.assert_called_once()

    def test_cache_key_includes_template_and_encode_options(self):
        self._render()
        self._render(template_kwargs={"enable_thinking": True})
        self._render(encode_kwargs={"add_special_tokens": True})

        self.assertEqual(
            self.tokenizer_manager.tokenizer.apply_chat_template.call_count,
            3,
        )
        self.assertEqual(self.tokenizer_manager.tokenizer.encode.call_count, 3)

    def test_cache_key_tracks_tokenizer_chat_template_updates(self):
        self.tokenizer_manager.tokenizer.chat_template = "template-v1"
        self._render()
        self.tokenizer_manager.tokenizer.chat_template = "template-v2"
        self._render()

        self.assertEqual(
            self.tokenizer_manager.tokenizer.apply_chat_template.call_count,
            2,
        )

    def test_cache_key_distinguishes_dict_key_order(self):
        """A tool schema sent in a different key order must not reuse the other order's render."""
        sorted_tools = [{"function": {"name": "f", "parameters": {"a": 1, "b": 2}}}]
        sent_tools = [{"function": {"name": "f", "parameters": {"b": 2, "a": 1}}}]
        self._render(tools=sorted_tools)
        self._render(tools=sent_tools)

        self.assertEqual(
            self.tokenizer_manager.tokenizer.apply_chat_template.call_count,
            2,
        )

    def test_non_serializable_input_bypasses_cache(self):
        messages = [{"role": "user", "content": object()}]
        self._render(messages=messages)
        self._render(messages=messages)

        self.assertEqual(
            self.tokenizer_manager.tokenizer.apply_chat_template.call_count,
            2,
        )
        self.assertEqual(self.tokenizer_manager.tokenizer.encode.call_count, 2)
        self.tokenizer_manager.tokenizer.decode.assert_not_called()


class TestPythonChatTemplateSegments(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", default_chat_template_kwargs=None),
            role="tokenizer",
        )
        backend = BackendTokenizer(
            tokenizer_models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]")
        )
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", eos_token="<|endoftext|>"
        )
        self.tokenizer.add_tokens(
            ["hello", "[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>"]
        )
        install_python_chat_template(self.tokenizer, GLM53)
        tokenizer_manager = _MockTokenizerManager()
        tokenizer_manager.tokenizer = self.tokenizer
        template_manager = _MockTemplateManager()
        template_manager.python_chat_template = GLM53
        self.chat = OpenAIServingChat(tokenizer_manager, template_manager)
        self.messages = [{"role": "user", "content": "hello there"}]

    def _render(self, template_kwargs):
        return self.chat._render_and_encode_chat_template(
            self.messages,
            tools=None,
            template_kwargs=template_kwargs,
            encode_kwargs={},
            use_cache=False,
        )[0]

    def test_template_variables_encode_the_rendered_segments(self):
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.encode_prompt_segments",
            wraps=encode_prompt_segments,
        ) as encode:
            ids = self._render({"reasoning_effort": "low"})
            # An apply_chat_template argument goes through apply_chat_template.
            documents_ids = self._render(
                {"reasoning_effort": "low", "documents": [{"title": "t", "text": "x"}]}
            )
        self.assertEqual(encode.call_count, 1)
        rendered = self.tokenizer.apply_chat_template(
            self.messages,
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort="low",
        )
        self.assertEqual(ids, self.tokenizer.encode(rendered))
        self.assertEqual(documents_ids, ids)

    def test_final_assistant_turn_preserves_reasoning(self):
        """A final assistant reply with reasoning used to render as a user turn."""
        self.tokenizer.add_tokens(["<think>", "</think>", "reason", "answer"])
        request = ChatCompletionRequest(
            model="x",
            messages=[
                *self.messages,
                {
                    "role": "assistant",
                    "reasoning_content": "reason",
                    "content": "answer",
                },
            ],
        )
        result = self.chat._apply_jinja_template(request, None, False)
        suffix = self.tokenizer.encode(
            "<|assistant|><think>reason</think>answer<|assistant|><think>"
        )
        self.assertEqual(result.prompt_ids[-len(suffix) :], suffix)


class ServingChatTestCase(CustomTestCase):
    def test_gemma4_text_disables_skipping_special_tokens(self):
        for model_type, skip_special_tokens in (
            ("gemma4_text", False),
            ("gemma4", False),
            ("llama", True),
        ):
            with self.subTest(model_type=model_type):
                self.tm.model_config.hf_config.model_type = model_type
                chat = OpenAIServingChat(self.tm, self.template_manager)
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "Hi"}],
                    input_ids=[1],
                    skip_special_tokens=True,
                )
                chat._process_messages(request, is_multimodal=False)
                self.assertEqual(request.skip_special_tokens, skip_special_tokens)

    # ------------- common fixtures -------------
    @classmethod
    def setUpClass(cls):
        # The per-test collection in _close_event_loops would otherwise walk
        # every object the imports created; freezing the survivors of one
        # collection makes it scan only what tests allocate.
        gc.collect()
        gc.freeze()
        cls.addClassCleanup(gc.unfreeze)

    def setUp(self):
        # The serving layer reads its config from the bags, so the fixture has
        # to publish one rather than hang the values off a mock manager.
        reset_context()
        self.addCleanup(reset_context)
        # Tests drive coroutines through get_or_create_event_loop(), which
        # creates a fresh loop per call and leaves the previous one unclosed.
        # Finalize those loops here, between tests: if the cyclic GC collects
        # one mid-import, its ResourceWarning imports tracemalloc while the
        # outer import still holds the module-lock bookkeeping, which raises
        # KeyError from importlib._bootstrap on Python < 3.12.
        self.addCleanup(self._close_event_loops)
        publish(
            ServerArgs(
                model_path="dummy",
                revision=None,
                enable_cache_report=False,
                tool_call_parser="hermes",
                reasoning_parser=None,
                stream_response_default_include_usage=False,
                default_chat_template_kwargs=None,
            ),
            role="tokenizer",
        )
        self.tm = _MockTokenizerManager()
        self.template_manager = _MockTemplateManager()
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        self.tm.tokenizer.reset_mock()

        # frequently reused requests
        self.basic_req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            session_id="session-1",
            temperature=0.7,
            max_tokens=100,
            stream=False,
        )
        self.stream_req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            temperature=0.7,
            max_tokens=100,
            stream=True,
        )

        self.fastapi_request = Mock(spec=Request)
        self.fastapi_request.headers = {}

    def test_non_streaming_cache_headers_preserve_the_model_for_internal_callers(self):
        """Usage headers must not turn the internal model into an HTTP response."""
        _use_chat_encoding(self.chat, "kimi_k3")
        ledger = {"ttl_seconds": 300, "read_tokens": 256, "write_tokens": 512}
        for prefix, physical, cache_usage in (
            ("", 0, None),
            ("", 1920, None),
            ("", 1920, ledger),
            ("X-Sgl", 1920, ledger),
            ("x-SGL", 1920, ledger),
            ("X-Billing", 1920, ledger),
        ):
            with self.subTest(prefix=prefix, physical=physical, ledger=cache_usage):
                event = _spec_result(0)
                event["meta_info"].update(
                    prompt_tokens=1922, cached_tokens=physical, cache_usage=cache_usage
                )

                async def generate(*_args, **_kwargs):
                    yield event

                self.tm.generate_request = generate
                with envs.SGLANG_USAGE_HEADER_PREFIX.override(prefix):
                    response = asyncio.run(
                        self.chat._handle_non_streaming_request(
                            Mock(), self.basic_req, self.fastapi_request
                        )
                    )
                self.assertIsInstance(response, ChatCompletionResponse)
                self.assertEqual(response.choices[0].message.content, "choice-0")
                headers = response._response_headers
                self.assertEqual(headers["X-Sgl-Cached-Tokens"], str(physical))
                self.assertEqual(
                    sum(name.lower() == "x-sgl-cached-tokens" for name in headers), 1
                )
                body = response.model_dump()
                self.assertNotIn("_response_headers", body)
                self.assertNotIn("X-Sgl-Cached-Tokens", response.model_dump_json())
                self.assertEqual(body["usage"]["prompt_tokens"], 1919)
                if cache_usage is not None:
                    self.assertEqual(body["usage"]["cached_tokens"], 256)
                    self.assertEqual(
                        body["usage"]["prompt_tokens_details"]["cached_tokens"], 256
                    )
                    self.assertEqual(headers["Msh-Usage-Cache-Write-Tokens-5m"], "512")
                    self.assertEqual(headers["Msh-Usage-Cache-Write-Tokens-1h"], "0")
                else:
                    self.assertNotIn("cached_tokens", body["usage"])
                if prefix:
                    self.assertEqual(headers[f"{prefix}-Prompt-Tokens"], "1919")
                if prefix == "X-Billing":
                    self.assertEqual(headers["X-Billing-Cached-Tokens"], "256")

    def test_streaming_cache_header_uses_first_engine_count_without_usage_opt_in(self):
        """The physical snapshot survives later events and differs from Redis usage."""
        _use_chat_encoding(self.chat, "kimi_k3")
        for physical, include_usage, ttl in ((0, False, 300), (1920, True, 3600)):
            with self.subTest(physical=physical, include_usage=include_usage, ttl=ttl):
                first = _spec_result(0)
                first["meta_info"].update(
                    prompt_tokens=1922,
                    cached_tokens=physical,
                    finish_reason=None,
                    cache_usage={
                        "ttl_seconds": ttl,
                        "read_tokens": 256,
                        "write_tokens": 512,
                    },
                )
                final = copy.deepcopy(first)
                final["meta_info"].update(
                    cached_tokens=128, finish_reason={"type": "stop"}
                )

                async def generate(*_args, **_kwargs):
                    yield first
                    yield final

                self.tm.generate_request = generate
                request = self.stream_req.model_copy(
                    update={
                        "stream_options": StreamOptions(include_usage=include_usage)
                    }
                )

                async def collect():
                    response = await self.chat._handle_streaming_request(
                        Mock(), request, self.fastapi_request
                    )
                    self.assertIsInstance(response, StreamingResponse)
                    self.assertEqual(
                        response.headers["X-Sgl-Cached-Tokens"], str(physical)
                    )
                    chunks = [chunk async for chunk in response.body_iterator]
                    self.assertEqual(
                        response.headers["X-Sgl-Cached-Tokens"], str(physical)
                    )
                    return response, chunks

                with envs.SGLANG_USAGE_HEADER_PREFIX.override(""):
                    response, chunks = asyncio.run(collect())
                frames = self._parse_chunks(chunks)
                self.assertEqual(frames[0]["choices"][0]["delta"]["role"], "assistant")
                self.assertIsNone(frames[0].get("usage"))
                self.assertEqual(chunks[-1], "data: [DONE]\n\n")
                summaries = [frame for frame in frames if not frame.get("choices")]
                self.assertEqual(len(summaries), int(include_usage))
                if include_usage:
                    self.assertEqual(summaries[0]["usage"]["cached_tokens"], 256)
                    self.assertEqual(
                        summaries[0]["usage"]["prompt_tokens_details"]["cached_tokens"],
                        256,
                    )
                self.assertEqual(
                    response.headers["Msh-Usage-Cache-Write-Tokens-5m"],
                    "512" if ttl == 300 else "0",
                )
                self.assertEqual(
                    response.headers["Msh-Usage-Cache-Write-Tokens-1h"],
                    "512" if ttl == 3600 else "0",
                )

    def test_theoretical_cache_header_uses_first_event_only_when_streaming(self):
        """X-Sgl-Cache-Gt is internal: streams send the first event's result,
        non-streaming responses the final one, and neither body carries it."""
        final_gt = {"st": "ok", "p": 1922, "h": 1792, "c": 0, "h1": 1792, "m5": 1536}
        first = _spec_result(0)
        first["meta_info"].update(
            prompt_tokens=1922,
            cached_tokens=0,
            finish_reason=None,
            cache_gt={"st": "late"},
        )
        final = copy.deepcopy(first)
        final["meta_info"].update(finish_reason={"type": "stop"}, cache_gt=final_gt)

        async def generate_stream(*_args, **_kwargs):
            yield first
            yield final

        async def stream():
            response = await self.chat._handle_streaming_request(
                Mock(), self.stream_req, self.fastapi_request
            )
            chunks = [chunk async for chunk in response.body_iterator]
            return response.headers, "".join(chunks)

        self.tm.generate_request = generate_stream
        with envs.SGLANG_USAGE_HEADER_PREFIX.override(""):
            headers, body = asyncio.run(stream())
        self.assertEqual(headers["X-Sgl-Cache-Gt"], "v=1;st=late")
        self.assertNotIn("cache_gt", body)

        async def generate_once(*_args, **_kwargs):
            yield final

        self.tm.generate_request = generate_once
        with envs.SGLANG_USAGE_HEADER_PREFIX.override(""):
            response = asyncio.run(
                self.chat._handle_non_streaming_request(
                    Mock(), self.basic_req, self.fastapi_request
                )
            )
        self.assertEqual(
            response._response_headers["X-Sgl-Cache-Gt"],
            "v=1;st=ok;p=1922;h=1792;c=0;h1=1792;m5=1536",
        )
        self.assertNotIn("cache_gt", response.model_dump_json())

    def test_cache_header_uses_prefill_measurement_only_on_decode(self):
        """A warm decode cache cannot conceal a cold or unmeasured prefill."""
        _use_chat_encoding(self.chat, "kimi_k3")
        for mode, prefill_meta, expected in (
            ("decode", {"prefill_cached_tokens": 0}, "0"),
            ("decode", {"prefill_cached_tokens": 512}, "512"),
            ("decode", {"prefill_cached_tokens": 1920}, "1920"),
            ("decode", {}, None),
            ("decode", {"prefill_cached_tokens": None}, None),
            ("null", {"prefill_cached_tokens": 0}, "1920"),
            ("prefill", {"prefill_cached_tokens": 0}, "1920"),
        ):
            for streaming in (False, True):
                with self.subTest(mode=mode, prefill=prefill_meta, stream=streaming):
                    first = _spec_result(0)
                    first["meta_info"].update(
                        prompt_tokens=2051,
                        cached_tokens=1920,
                        cache_usage={
                            "ttl_seconds": 300,
                            "read_tokens": 256,
                            "write_tokens": 512,
                        },
                        **prefill_meta,
                    )
                    final = copy.deepcopy(first)
                    final["meta_info"].update(
                        cached_tokens=2048, prefill_cached_tokens=2048
                    )
                    if streaming:
                        first["meta_info"]["finish_reason"] = None

                    async def generate(*_args, **_kwargs):
                        yield first
                        if streaming:
                            yield final

                    self.tm.generate_request = generate

                    async def run():
                        if streaming:
                            response = await self.chat._handle_streaming_request(
                                Mock(), self.stream_req, self.fastapi_request
                            )
                            headers = dict(response.headers)
                            chunks = [chunk async for chunk in response.body_iterator]
                            self.assertEqual(chunks[-1], "data: [DONE]\n\n")
                            self.assertEqual(dict(response.headers), headers)
                            return headers
                        response = await self.chat._handle_non_streaming_request(
                            Mock(), self.basic_req, self.fastapi_request
                        )
                        self.assertEqual(
                            response.usage.prompt_tokens_details.cached_tokens, 256
                        )
                        return response._response_headers

                    # Configurable usage headers also expose Redis reads; they
                    # must not substitute for an absent Prefill measurement.
                    with get_disagg().override(disaggregation_mode=mode):
                        with envs.SGLANG_USAGE_HEADER_PREFIX.override("X-Sgl"):
                            headers = asyncio.run(run())
                    headers = {key.lower(): value for key, value in headers.items()}
                    if expected is None:
                        self.assertNotIn("x-sgl-cached-tokens", headers)
                    else:
                        self.assertEqual(headers["x-sgl-cached-tokens"], expected)
                    self.assertEqual(headers["msh-usage-cache-write-tokens-5m"], "512")
                    self.assertEqual(headers["msh-usage-cache-write-tokens-1h"], "0")

    def test_failed_initial_result_has_no_physical_cache_header(self):
        """A failed first result must not look like a measured successful request."""
        _use_chat_encoding(self.chat, "kimi_k3")
        for finish_reason in ("abort", "error", {"type": "abort"}, {"type": "error"}):
            for mode, prefix in (
                ("null", ""),
                ("decode", "X-Sgl"),
                ("decode", "x-SGL"),
            ):
                with self.subTest(
                    finish_reason=finish_reason, prefix=prefix, mode=mode
                ):
                    with (
                        get_disagg().override(disaggregation_mode=mode),
                        envs.SGLANG_USAGE_HEADER_PREFIX.override(prefix),
                    ):
                        headers = self.chat._usage_headers(
                            {
                                "prompt_tokens": 1922,
                                "cached_tokens": 1920,
                                "prefill_cached_tokens": 512,
                                "finish_reason": finish_reason,
                            }
                        )
                    self.assertNotIn(
                        "x-sgl-cached-tokens", {h.lower() for h in headers}
                    )

    def test_undeclared_tools_run_the_tool_parser_only_for_the_m3_parser(self):
        """With no tools declared the M3 model can still call a tool; only its parser runs anyway."""
        user = [{"role": "user", "content": "Hi?"}]
        undeclared = (
            ChatCompletionRequest(model="x", messages=user),
            ChatCompletionRequest(model="x", messages=user, tools=[]),
        )
        for request in undeclared:
            self.assertFalse(self.chat._tool_call_parsing_active(request))

        self.chat.tool_call_parser = "minimax-m3"
        for request in undeclared:
            self.assertTrue(self.chat._tool_call_parsing_active(request))
        declared_none = ChatCompletionRequest(
            model="x",
            messages=user,
            tools=[{"type": "function", "function": {"name": "lookup"}}],
            tool_choice="none",
        )
        self.assertFalse(self.chat._tool_call_parsing_active(declared_none))

    def test_m3_request_contract_rejects_what_the_template_cannot_honor(self):
        """The M3 format check requires 400 for these; other models keep accepting them."""
        weather = {"name": "get_weather", "arguments": "{}"}
        calls = [
            {"id": "call_1", "type": "function", "function": weather},
            {"id": "call_2", "type": "function", "function": weather},
        ]
        user = {"role": "user", "content": "Hi?"}
        cases = {
            "thinking unknown": {"messages": [user], "thinking": {"type": "off"}},
            "effort none": {"messages": [user], "reasoning_effort": "none"},
            "effort minimal": {"messages": [user], "reasoning_effort": "minimal"},
            "effort numeric": {"messages": [user], "reasoning_effort": 0.5},
            "effort none via reasoning": {
                "messages": [user],
                "reasoning": {"effort": "none"},
            },
            "effort none via template kwargs": {
                "messages": [user],
                "chat_template_kwargs": {"reasoning_effort": "none"},
            },
            "root not first": {
                "messages": [user, {"role": "root", "content": "You are A."}]
            },
            "unanswered call": {
                "messages": [
                    user,
                    {"role": "assistant", "content": None, "tool_calls": calls},
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                ]
            },
            "mismatched call id": {
                "messages": [
                    user,
                    {"role": "assistant", "content": None, "tool_calls": calls[:1]},
                    {"role": "tool", "tool_call_id": "call_9", "content": "sunny"},
                ]
            },
        }
        for is_m3 in (False, True):
            self.chat.is_minimax_m3 = is_m3
            for name, fields in cases.items():
                with self.subTest(is_m3=is_m3, case=name):
                    error = self.chat._validate_request(
                        ChatCompletionRequest(model="x", **fields)
                    )
                    self.assertEqual(error is not None, is_m3)

    def test_m3_request_contract_accepts_valid_requests(self):
        """Disabled thinking, every listed effort, a trailing tool call, a leading root
        and answered calls in any order are valid M3 requests."""
        self.chat.is_minimax_m3 = True
        weather = {"name": "get_weather", "arguments": "{}"}
        calls = [
            {"id": "call_1", "type": "function", "function": weather},
            {"id": "call_2", "type": "function", "function": weather},
        ]
        user = {"role": "user", "content": "Hi?"}
        for fields in (
            {"messages": [user], "thinking": {"type": "disabled"}},
            *(
                {"messages": [user], "reasoning_effort": effort}
                for effort in ("low", "medium", "high", "xhigh", "max")
            ),
            {
                "messages": [
                    user,
                    {"role": "assistant", "content": None, "tool_calls": calls[:1]},
                ]
            },
            {
                "messages": [
                    {"role": "root", "content": "You are A."},
                    user,
                    {"role": "assistant", "content": None, "tool_calls": calls},
                    {"role": "tool", "tool_call_id": "call_2", "content": "rain"},
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                    {"role": "user", "content": "Thanks"},
                ]
            },
        ):
            with self.subTest(fields=fields):
                request = ChatCompletionRequest(model="x", **fields)
                self.assertIsNone(self.chat._validate_request(request))

    def test_m3_thinking_mode_follows_request_intent(self):
        """thinking outranks reasoning_effort, an effort never changes the thinking
        mode, and the effort is dropped once thinking is off."""
        from sglang.srt.entrypoints.openai.serving_chat import (
            _normalize_minimax_m3_request,
        )

        user = [{"role": "user", "content": "Hi?"}]
        for fields, mode, effort in (
            ({"reasoning_effort": "high"}, None, "high"),
            (
                {"reasoning_effort": "high", "thinking": {"type": "adaptive"}},
                "adaptive",
                "high",
            ),
            (
                {"reasoning_effort": "high", "thinking": {"type": "disabled"}},
                "disabled",
                None,
            ),
            (
                {
                    "reasoning_effort": "high",
                    "chat_template_kwargs": {"thinking_mode": "adaptive"},
                },
                "adaptive",
                "high",
            ),
        ):
            request = ChatCompletionRequest(model="x", messages=user, **fields)
            _normalize_minimax_m3_request(request)
            with self.subTest(fields=fields):
                self.assertEqual(
                    request.chat_template_kwargs.get("thinking_mode"), mode
                )
                self.assertEqual(request.reasoning_effort, effort)

    def test_m3_effort_from_template_kwargs_is_normalized(self):
        """An effort sent in chat_template_kwargs or set by the server is normalized
        like the top-level one, a server default outside the enum is dropped rather
        than rejected, and a server default never overrides thinking the request
        turned off."""
        self.chat.is_minimax_m3 = True
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        user = [{"role": "user", "content": "Hi?"}]
        enabled = {"thinking_mode": "enabled"}
        # (request fields, server defaults, rendered effort, rendered thinking_mode):
        # the request's own settings outrank the server defaults, which fill gaps.
        cases = (
            ({}, {"reasoning_effort": "none"}, None, None),
            ({"chat_template_kwargs": {"reasoning_effort": "high"}}, {}, "high", None),
            ({"thinking": {"type": "disabled"}}, enabled, None, "disabled"),
            ({}, {**enabled, "reasoning_effort": "high"}, "high", "enabled"),
        )
        for fields, server_defaults, effort, mode in cases:
            self.chat.default_chat_template_kwargs = server_defaults
            request = ChatCompletionRequest(model="x", messages=user, **fields)
            self.chat._convert_to_internal_request(request, self.fastapi_request)
            kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
            with self.subTest(fields=fields, server_defaults=server_defaults):
                self.assertEqual(kwargs.get("reasoning_effort"), effort)
                self.assertEqual(kwargs.get("thinking_mode"), mode)
        self.chat.default_chat_template_kwargs = {}

    def test_m3_tool_results_render_in_call_order(self):
        """The M3 template pairs tool results by position, so results sent out of
        order reach it in call order."""
        self.chat.is_minimax_m3 = True
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        weather = {"name": "get_weather", "arguments": "{}"}
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": "Weather?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": weather},
                        {"id": "call_2", "type": "function", "function": weather},
                    ],
                },
                {"role": "tool", "tool_call_id": "call_2", "content": "rain"},
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            ],
        )
        self.chat._process_messages(request, is_multimodal=False)
        rendered = self.tm.tokenizer.apply_chat_template.call_args[0][0]
        self.assertEqual(
            [m["tool_call_id"] for m in rendered if m["role"] == "tool"],
            ["call_1", "call_2"],
        )

    def test_root_message_tools_are_effective_tools(self):
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {
                    "role": "root",
                    "content": "You are A.",
                    "tools": [{"type": "function", "function": {"name": "lookup"}}],
                },
                {"role": "user", "content": "Hi?"},
            ],
        )
        self.assertEqual(
            [tool.function.name for tool in self.chat._effective_tools(request)],
            ["lookup"],
        )
        self.assertEqual(request.tool_choice, "auto")

    @staticmethod
    def _close_event_loops():
        try:
            loop = asyncio.get_event_loop_policy().get_event_loop()
        except RuntimeError:
            loop = None
        if loop is not None and not loop.is_closed():
            loop.close()
        asyncio.set_event_loop(None)
        gc.collect()

    @staticmethod
    def _render_tool_results_in_call_order(messages, **kwargs):
        """Block-level tool_call_id association, like the GLM chat templates."""
        del kwargs
        rendered = []
        index = 0
        while index < len(messages):
            message = messages[index]
            index += 1
            tool_calls = message.get("tool_calls") or []
            if message.get("role") != "assistant" or not tool_calls:
                continue
            run = []
            while index < len(messages) and messages[index].get("role") == "tool":
                run.append(messages[index])
                index += 1
            by_id = {result.get("tool_call_id"): result for result in run}
            for tool_call in tool_calls:
                result = by_id.get(tool_call.get("id"))
                if result is None:
                    continue
                for part in result.get("content") or []:
                    if part.get("type") == "text":
                        rendered.append(part.get("text", ""))
                    else:
                        rendered.append(f"<{part.get('type')}>")
        return "".join(rendered)

    @staticmethod
    def _tool_round(call_ids, result_ids, part_type="image_url"):
        assistant = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": call_id, "function": {"name": call_id, "arguments": {}}}
                for call_id in call_ids
            ],
        }
        part_key = {"image_url": "image_url", "video_url": "video_url"}[part_type]
        results = [
            {
                "role": "tool",
                "tool_call_id": result_id,
                "content": [{"type": part_type, part_key: {"url": result_id}}],
            }
            for result_id in result_ids
        ]
        return [assistant] + results

    def test_canonicalize_tool_message_order_sorts_media_runs(self):
        messages = self._tool_round(
            ["call-a", "call-b"], ["call-b", "call-a"]
        ) + self._tool_round(["call-c", "call-d"], ["call-d", "call-c"], "video_url")

        canonical = self.chat._canonicalize_tool_message_order(messages)

        self.assertEqual(
            [
                message["tool_call_id"]
                for message in canonical
                if message.get("role") == "tool"
            ],
            ["call-a", "call-b", "call-c", "call-d"],
        )

    def _install_qwen4_processor(self, normalize):
        from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

        class Qwen4VLProcessor:
            chat_template = None

        processor = Qwen4VLProcessor()
        processor.tokenizer = self.tm.tokenizer
        if normalize is not None:
            processor.normalize_messages = normalize
        self.tm.processor = processor
        self.tm.mm_processor = QwenVLImageProcessor.__new__(QwenVLImageProcessor)
        self.tm.mm_processor._processor = processor

    def _qwen4_media_chat(self, normalize):
        # Render in call order independently of the processor's normalization.
        render = self._render_tool_results_in_call_order

        class Qwen4Tokenizer:
            chat_template = None

            def apply_chat_template(self, messages, **kwargs):
                return list(render(messages).encode())

            def decode(self, ids):
                return bytes(ids).decode()

        self.tm.tokenizer = Qwen4Tokenizer()
        self._install_qwen4_processor(normalize)
        self.tm.model_config.hf_config.model_type = "qwen4_exp"
        template = TemplateManager()
        template.load_chat_template(self.tm, None, "dummy")
        return OpenAIServingChat(self.tm, template)

    def test_qwen4_tool_media_follows_prompt_order_across_turns(self):
        """Native Qwen4 renders in call order even when results arrive reversed."""

        def normalize(messages, *, preserve_thinking):
            return [messages[i] for i in (0, 2, 1, 3, 5, 4)]

        normalizer = Mock(side_effect=normalize)
        chat = self._qwen4_media_chat(normalizer)
        first = self._tool_round(["a", "b"], ["b", "a"])
        second = self._tool_round(["b", "a"], ["a", "b"], "video_url")
        for tool in first[1:] + second[1:]:
            label = tool["tool_call_id"]
            tool["content"].insert(0, {"type": "text", "text": label})
        for tool in first[1:]:
            tool["content"].append(
                {"type": "audio_url", "audio_url": {"url": tool["tool_call_id"]}}
            )
        first[2]["content"].append({"type": "image_url", "image_url": {"url": "a2"}})
        for preserve in (True, False):
            with self.subTest(preserve=preserve):
                request = ChatCompletionRequest(
                    model="x",
                    messages=first + second,
                    chat_template_kwargs={"preserve_thinking": preserve},
                )
                original = request.model_dump()
                result = chat._apply_jinja_template(request, None, is_multimodal=True)

                self.assertEqual(
                    normalizer.call_args.kwargs,
                    request.chat_template_kwargs,
                )
                self.assertEqual(
                    result.prompt,
                    "a<image><audio><image>b<image><audio>b<video>a<video>",
                )
                self.assertEqual(
                    [image.url for image in result.image_data], ["a", "a2", "b"]
                )
                self.assertEqual(result.audio_data, ["a", "b"])
                self.assertEqual(result.video_data, ["b", "a"])
                self.assertEqual(request.model_dump(), original)

    def test_qwen4_without_processor_normalizer(self):
        request = ChatCompletionRequest(
            model="x", messages=self._tool_round(["a"], ["a"])
        )
        chat = self._qwen4_media_chat(None)
        result = chat._apply_jinja_template(request, None, is_multimodal=True)
        self.assertEqual(result.prompt, "<image>")
        self.assertEqual(result.image_data[0].url, "a")

    def test_qwen4_compat_jinja_uses_detected_tool_order(self):
        self.tm.server_args.reasoning_parser = "qwen4"
        self.tm.model_config.hf_config.model_type = "qwen4_moe"
        normalizer = Mock()
        self._install_qwen4_processor(normalizer)
        tokenizer = self.tm.tokenizer
        tokenizer.get_vocab.return_value = {}
        tokenizer.encode.side_effect = lambda text: list(text.encode())
        tokenizer.decode.side_effect = lambda ids: bytes(ids).decode()

        def render(messages, *, tokenize, **kwargs):
            prompt = _compile_jinja_template(tokenizer.chat_template).render(
                messages=messages
            )
            return tokenizer.encode(prompt) if tokenize else prompt

        tokenizer.apply_chat_template.side_effect = render
        messages = self._tool_round(["a", "b"], ["b", "a"])
        for tool in messages[1:]:
            tool["content"].insert(0, {"type": "text", "text": tool["tool_call_id"]})
        request = ChatCompletionRequest(model="x", messages=messages)
        for field, order in (("m.content[0].text", "ba"), ("m.tool_call_id", "ab")):
            with self.subTest(field=field):
                tokenizer.chat_template = (
                    "{% for m in messages if m.role == 'tool' %}"
                    "{{ " + field + " }}<image>{% endfor %}"
                )
                template = TemplateManager()
                template.load_chat_template(self.tm, None, "dummy")
                chat = OpenAIServingChat(self.tm, template)
                result = chat._apply_jinja_template(request, None, is_multimodal=True)
                self.assertEqual(result.prompt, "".join(c + "<image>" for c in order))
                self.assertEqual(
                    [image.url for image in result.image_data], list(order)
                )
                normalizer.assert_not_called()

    def test_jinja_text_tool_result_order_follows_model_not_parser(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        cases = (
            ("gigachat4", None, ["call-a", "call-b"]),
            ("gigachat4", "gigachat4", ["call-a", "call-b"]),
            ("gigachat3_5", None, ["call-b", "call-a"]),
        )
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": "Compare both results."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": call_id, "arguments": "{}"},
                        }
                        for call_id in ("call-a", "call-b")
                    ],
                },
                {"role": "tool", "tool_call_id": "call-b", "content": "result-b"},
                {"role": "tool", "tool_call_id": "call-a", "content": "result-a"},
            ],
        )
        self.tm.tokenizer.apply_chat_template.return_value = "rendered"
        for model_type, parser, expected_order in cases:
            with self.subTest(model_type=model_type, parser=parser):
                self.tm.model_config.hf_config.model_type = model_type
                self.tm.server_args.tool_call_parser = parser
                chat = OpenAIServingChat(self.tm, self.template_manager)

                chat._apply_jinja_template(request, None, is_multimodal=False)

                rendered = self.tm.tokenizer.apply_chat_template.call_args[0][0]
                self.assertEqual(
                    [m["tool_call_id"] for m in rendered if m["role"] == "tool"],
                    expected_order,
                )
                self.assertEqual(
                    [m.tool_call_id for m in request.messages if m.role == "tool"],
                    ["call-b", "call-a"],
                )

    def test_canonicalize_tool_message_order_keeps_unassociable_runs(self):
        cases = {
            "unknown_id": (["call-a", "call-b"], ["call-b", "call-z"]),
            "duplicate_result_id": (["call-a", "call-b"], ["call-b", "call-b"]),
            "missing_call_id": ([None, "call-b"], ["call-b", None]),
        }
        for name, (call_ids, result_ids) in cases.items():
            with self.subTest(name=name):
                messages = self._tool_round(call_ids, result_ids)
                canonical = self.chat._canonicalize_tool_message_order(messages)
                self.assertEqual(canonical, messages)

    def test_canonicalize_tool_message_order_keeps_text_only_runs(self):
        messages = self._tool_round(["call-a", "call-b"], ["call-b", "call-a"])
        for message in messages[1:]:
            message["content"] = [{"type": "text", "text": "done"}]

        canonical = self.chat._canonicalize_tool_message_order(messages)

        self.assertEqual(canonical, messages)

    def test_jinja_path_recovers_tool_result_images_only_when_template_needs_it(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "openai"
        self.template_manager.jinja_template_may_reorder_tool_results = (
            jinja_template_may_reorder_tool_results(_TOOL_RESULT_REORDER_TEMPLATE)
        )
        self.assertTrue(self.template_manager.jinja_template_may_reorder_tool_results)
        self.tm.tokenizer.apply_chat_template.side_effect = (
            self._render_tool_results_in_call_order
        )
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": "inspect"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-a",
                            "type": "function",
                            "function": {"name": "a", "arguments": {}},
                        },
                        {
                            "id": "call-b",
                            "type": "function",
                            "function": {"name": "b", "arguments": {}},
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-b",
                    "content": [{"type": "image_url", "image_url": {"url": "image-b"}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-a",
                    "content": [{"type": "image_url", "image_url": {"url": "image-a"}}],
                },
            ],
        )

        result = self.chat._apply_jinja_template(request, None, is_multimodal=True)

        self.assertEqual(
            [item.url for item in result.image_data], ["image-a", "image-b"]
        )
        self.assertEqual(self.tm.tokenizer.apply_chat_template.call_count, 1)
        rendered_messages = self.tm.tokenizer.apply_chat_template.call_args[0][0]
        self.assertEqual(
            [m.get("tool_call_id") for m in rendered_messages if "tool_call_id" in m],
            ["call-a", "call-b"],
        )

        # An already-ordered request must produce the exact same render input.
        ordered_request = ChatCompletionRequest(
            model="x",
            messages=request.messages[:2] + request.messages[2:][::-1],
        )
        self.tm.tokenizer.apply_chat_template.reset_mock()
        self.chat._apply_jinja_template(ordered_request, None, is_multimodal=True)
        self.tm.tokenizer.apply_chat_template.assert_not_called()

        self.template_manager.jinja_template_may_reorder_tool_results = False
        self.tm.tokenizer.apply_chat_template.reset_mock()
        result = self.chat._apply_jinja_template(request, None, is_multimodal=True)
        self.assertEqual(
            [item.url for item in result.image_data], ["image-b", "image-a"]
        )
        self.assertEqual(self.tm.tokenizer.apply_chat_template.call_count, 1)

    def test_parsers_follow_the_control_plane_overlay(self):
        """Template detection records the parsers through `override`, so they
        answer from the bags; `ServerArgs` keeps the launcher's seed."""
        self.tm.server_args.tool_call_parser = "auto"
        self.tm.server_args.reasoning_parser = "auto"
        self.tm._config_overrides.update(
            {"tool_call_parser": "qwen", "reasoning_parser": None}
        )

        chat = OpenAIServingChat(self.tm, self.template_manager)

        self.assertEqual(chat.tool_call_parser, "qwen")
        self.assertIsNone(chat.reasoning_parser)
        self.assertEqual(self.tm.server_args.tool_call_parser, "auto")

    def test_the_xgrammar_gate_follows_the_overlay(self):
        """A detected `reasoning_parser` must gate xgrammar, not the seed's "auto"."""
        self.tm.server_args.reasoning_parser = "auto"
        self.tm._config_overrides["reasoning_parser"] = "qwen3"
        chat = OpenAIServingChat(self.tm, self.template_manager)
        self.assertEqual(chat.reasoning_parser, "qwen3")
        # the gate reads the same value the parser was built from
        self.assertIsNotNone(chat.reasoning_parser)

    def test_text_only_model_rejects_media_before_generation(self):
        media_parts = {
            "image_url": {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image.png"},
            },
            "video_url": {
                "type": "video_url",
                "video_url": {"url": "https://example.com/video.mp4"},
            },
            "audio_url": {
                "type": "audio_url",
                "audio_url": {"url": "https://example.com/audio.wav"},
            },
        }

        for media_type, media_part in media_parts.items():
            with self.subTest(media_type=media_type):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe"},
                                media_part,
                            ],
                        }
                    ],
                )
                response = get_or_create_event_loop().run_until_complete(
                    self.chat.handle_request(request, self.fastapi_request)
                )
                error = json.loads(response.body)
                self.assertEqual(response.status_code, HTTPStatus.BAD_REQUEST)
                self.assertEqual(error["type"], "BadRequestError")
                self.assertIn(media_type, error["message"])
        self.tm.generate_request.assert_not_called()

    def test_media_validation_does_not_reject_supported_content(self):
        text_request = ChatCompletionRequest(
            model="x",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "tool_reference", "name": "get_weather"}],
                }
            ],
        )
        self.assertIsNone(self.chat._validate_request(text_request))

        self.tm.model_config.is_multimodal = True
        multimodal_request = ChatCompletionRequest(
            model="x",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/image.png"},
                        }
                    ],
                }
            ],
        )
        self.assertIsNone(self.chat._validate_request(multimodal_request))

    def test_output_limit_precedence_preserves_zero_during_validation(self):
        """A zero completion limit must not fall back during context validation."""
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.get_model",
            return_value=Mock(context_length=4),
        ):
            zero_limit = ChatCompletionRequest(
                messages=[{"role": "user", "content": "Hello"}],
                max_completion_tokens=0,
                max_tokens=5,
            )
            self.assertIsNone(self.chat._validate_request(zero_limit))

            excessive_limit = ChatCompletionRequest(
                messages=[{"role": "user", "content": "Hello"}],
                max_completion_tokens=5,
                max_tokens=0,
            )
            self.assertIn("too large", self.chat._validate_request(excessive_limit))

    def test_output_limit_boundary_and_auto_truncate_during_validation(self):
        """Only a limit above the context length is rejected, unless auto-truncating."""
        messages = [{"role": "user", "content": "Hello"}]
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.get_model",
            return_value=Mock(context_length=4),
        ):
            at_limit = ChatCompletionRequest(messages=messages, max_completion_tokens=4)
            self.assertIsNone(self.chat._validate_request(at_limit))

            above_limit = ChatCompletionRequest(
                messages=messages, max_completion_tokens=5
            )
            with patch(
                "sglang.srt.entrypoints.openai.serving_chat.get_serving",
                return_value=Mock(allow_auto_truncate=True),
            ):
                self.assertIsNone(self.chat._validate_request(above_limit))

    def test_request_stop_joins_non_list_template_stop_str(self):
        """A request's stop joins the template's stop strings when the template
        declares stop_str as a string or a tuple, not only as a list."""
        cases = {
            "phi-4-mm": ["<|end|>"],
            "minicpmv": ["<|im_end|>", "<|endoftext|>"],
        }
        for template_name, template_stop in cases.items():
            for request_stop in ("x", ["x", "y"]):
                with self.subTest(template=template_name, stop=request_stop):
                    self.template_manager.chat_template_name = template_name
                    request = ChatCompletionRequest(
                        model="x",
                        messages=[{"role": "user", "content": "Hi?"}],
                        stop=request_stop,
                    )
                    result = self.chat._apply_conversation_template(
                        request, is_multimodal=False
                    )
                    self.assertEqual(result.stop, template_stop + list(request_stop))

    def test_conversation_template_enable_thinking_suffix(self):
        """enable_thinking True / False appends the template's enable_thinking_suffix
        (MiniCPM-V 4.5: `<think>` or an empty think block, as its own chat template
        does). Left unset, it follows the reasoning parser: thinking with qwen3,
        nothing without one. Templates without a suffix are unchanged."""
        turn = "<|im_start|>user\nHi?<|im_end|>\n<|im_start|>assistant\n"

        def render(template, chat_template_kwargs):
            self.template_manager.chat_template_name = template
            request = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Hi?"}],
                chat_template_kwargs=chat_template_kwargs,
            )
            return self.chat._apply_conversation_template(
                request, is_multimodal=False
            ).prompt

        for parser in (None, "qwen3"):
            with self.subTest(reasoning_parser=parser):
                self.chat.reasoning_parser = parser
                self.chat._reasoning_detector = (
                    ReasoningParser.DetectorMap[parser]() if parser else None
                )
                self.assertEqual(
                    render("minicpmv-4.5", {"enable_thinking": False}),
                    turn + "<think>\n\n</think>\n\n",
                )
                self.assertEqual(
                    render("minicpmv-4.5", None), turn + ("<think>\n" if parser else "")
                )
                self.assertEqual(
                    render("minicpmv-4.5", {"enable_thinking": True}),
                    turn + "<think>\n",
                )
                self.assertNotIn(
                    "<think>", render("minicpmv", {"enable_thinking": False})
                )

    # ------------- conversion tests -------------

    def test_convert_to_internal_request_single(self):
        with (
            patch(
                "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
            ) as conv_mock,
            patch.object(self.chat, "_process_messages") as proc_mock,
        ):
            conv_ins = Mock()
            conv_ins.get_prompt.return_value = "Test prompt"
            conv_ins.image_data = conv_ins.audio_data = None
            conv_ins.modalities = []
            conv_ins.stop_str = ["</s>"]
            conv_mock.return_value = conv_ins

            proc_mock.return_value = MessageProcessingResult(
                "Test prompt",
                [1, 2, 3],
                None,
                None,
                [],
                ["</s>"],
                None,
            )

            self.basic_req.return_sampling_mask = True
            self.basic_req.sampling_logprobs_mode = "support"
            self.basic_req.return_meta_info = True
            adapted, processed = self.chat._convert_to_internal_request(self.basic_req)
            self.assertIsInstance(adapted, GenerateReqInput)
            self.assertFalse(adapted.stream)
            self.assertTrue(adapted.return_sampling_mask)
            self.assertEqual(adapted.sampling_logprobs_mode, "support")
            self.assertEqual(adapted.session_id, "session-1")
            self.assertEqual(processed, self.basic_req)

    def test_response_template_prefix_uses_prompt_token_ids(self):
        class ResponseTemplateAlias(ResponseTemplateToolDetector):
            pass

        processed_messages = MessageProcessingResult(
            "prompt decoded with default spacing",
            [1, 2, 3],
            None,
            None,
            [],
            [],
            None,
            uses_response_template=True,
        )
        self.chat.tool_call_parser = "response-template-alias"
        self.basic_req.input_ids = [1, 2, 3]
        self.basic_req.tools = [
            Tool(function=Function(name="get_weather", parameters={}))
        ]
        self.basic_req.tool_choice = "auto"
        self.tm.tokenizer.decode.return_value = "<first><second>"

        with (
            patch.dict(
                FunctionCallParser.ToolCallParserEnum,
                {"response-template-alias": ResponseTemplateAlias},
            ),
            patch.object(
                self.chat,
                "_process_messages",
                return_value=processed_messages,
            ),
        ):
            self.assertTrue(
                self.chat._requires_response_template_detokenization(self.basic_req)
            )
            _, request = self.chat._convert_to_internal_request(self.basic_req)

        self.assertEqual(request._response_parser_prefix, "<first><second>")
        self.tm.tokenizer.decode.assert_called_once_with(
            [1, 2, 3],
            skip_special_tokens=False,
            spaces_between_special_tokens=False,
        )

    def test_response_template_prefix_uses_engine_prompt_text(self):
        processed_messages = MessageProcessingResult(
            "exact engine prompt",
            [],
            None,
            None,
            [],
            [],
            None,
        )
        self.chat.reasoning_parser = "response_template"
        self.chat._reasoning_detector = ResponseTemplateReasoningDetector(
            response_template=_RESPONSE_TEMPLATE,
            prefix="",
        )
        self.tm.model_config.is_multimodal = True

        def render(request, is_multimodal):
            self.assertIsNone(request.chat_template_kwargs)
            return processed_messages

        with patch.object(
            self.chat,
            "_apply_conversation_template",
            side_effect=render,
        ):
            adapted, request = self.chat._convert_to_internal_request(self.basic_req)

        self.assertEqual(request._response_parser_prefix, "exact engine prompt")
        self.assertFalse(request.skip_special_tokens)
        self.assertFalse(adapted.sampling_params["spaces_between_special_tokens"])
        self.tm.tokenizer.decode.assert_not_called()

    def test_qwen4_reasoning_keeps_think_end_token(self):
        # Qwen4's </think> is a special token: skipping special tokens would drop
        # it, and the whole output would read as reasoning.
        self.chat.reasoning_parser = "qwen4"
        self.chat._reasoning_detector = ReasoningParser.DetectorMap["qwen4"]()
        processed_messages = MessageProcessingResult(
            "prompt", [], None, None, [], [], None
        )

        with patch.object(
            self.chat, "_apply_conversation_template", return_value=processed_messages
        ):
            _, request = self.chat._convert_to_internal_request(self.basic_req)

        self.assertFalse(request.skip_special_tokens)

    def _use_delimited_response_template(
        self,
        reasoning_parser,
        template=_DELIMITED_RESPONSE_TEMPLATE,
        tool_call_parser="beam",
    ):
        self.tm.tokenizer.response_template = template
        self.tm.tokenizer.encode.side_effect = lambda text, **_: (
            [7] if text == "</call>" else [1, 2, 3] if text else []
        )
        self.tm.model_config.is_multimodal = True
        self.chat.tool_call_parser = tool_call_parser
        self.chat.reasoning_parser = reasoning_parser
        self.chat._reasoning_detector = (
            ReasoningParser.DetectorMap[reasoning_parser](response_template=template)
            if reasoning_parser
            else None
        )
        # Always-on reasoning: the output grammar starts after the reasoning.
        self.template_manager.reasoning_config = (
            ReasoningToggleConfig(special_case="always") if reasoning_parser else None
        )

    @staticmethod
    def _stopped_on_token(text, token_id):
        return {
            "text": text,
            "meta_info": {
                "id": "chatcmpl-stopped",
                "prompt_tokens": 5,
                "completion_tokens": 9,
                "cached_tokens": 0,
                "weight_version": "default",
                "finish_reason": {"type": "stop", "matched": token_id},
            },
            "index": 0,
        }

    def _convert_rendered_as(self, prompt, request=None, **fields):
        if request is None:
            fields.setdefault("messages", [{"role": "user", "content": "Weather?"}])
            request = ChatCompletionRequest(model="x", **fields)
        # The engine, and so the response parsers, read the rendered prompt.
        rendered = MessageProcessingResult(
            prompt=prompt,
            prompt_ids=prompt,
            image_data=None,
            audio_data=None,
            video_data=None,
            modalities=[],
            stop=[],
        )
        with patch.object(
            self.chat, "_apply_conversation_template", return_value=rendered
        ):
            return self.chat._convert_to_internal_request(request)

    def test_response_template_parser_context_records_grammar_start(self):
        """JSON output starts where the reasoning grammar releases the constraint."""
        pattern_closed = {
            **_DELIMITED_RESPONSE_TEMPLATE,
            "fields": {
                **_DELIMITED_RESPONSE_TEMPLATE["fields"],
                "thinking": {"open": "<think>", "close_pattern": r"</think>\s+"},
            },
        }
        json_object = {"response_format": {"type": "json_object"}}
        cases = {
            "auto tool choice": ("beam", {"tools": [_WEATHER_TOOL]}, None),
            "response_format after reasoning": (
                "beam",
                json_object,
                GRAMMAR_AT_ANSWER,
            ),
            "response_format without reasoning": (
                None,
                {"tools": [_WEATHER_TOOL], **json_object},
                GRAMMAR_FROM_START,
            ),
            "response_format, reasoning without an end token": (
                "beam",
                json_object,
                GRAMMAR_FROM_START,
                pattern_closed,
            ),
        }
        for name, (reasoning_parser, fields, grammar_start, *template) in cases.items():
            with self.subTest(name):
                self._use_delimited_response_template(reasoning_parser, *template)
                _, request = self._convert_rendered_as("<assistant>", **fields)
                self.assertEqual(request._response_parser_grammar_start, grammar_start)

    def test_json_schema_after_reasoning_close_pattern(self):
        """A literal regex closer defers JSON with or without a tool lookahead."""
        template = copy.deepcopy(_DELIMITED_RESPONSE_TEMPLATE)
        vocab = {"</think>": 248069, "<tool_call>": 248058}
        for pattern in ("</think>", "</think>|(?=<tool_call>)"):
            with self.subTest(pattern=pattern):
                template["fields"]["thinking"] = {
                    "open": "<think>",
                    "close_pattern": pattern,
                }
                self._use_delimited_response_template("response_template", template)
                self.tm.tokenizer.get_added_vocab.return_value = vocab
                self.tm.tokenizer.encode.side_effect = lambda text, **_: (
                    [vocab[text]] if text in vocab else []
                )
                _, request = self._convert_rendered_as(
                    "<assistant><think>", response_format={"type": "json_object"}
                )
                self.assertEqual(
                    request._response_parser_grammar_start, GRAMMAR_AFTER_REASONING
                )

    def test_call_ended_by_another_stop_token_is_complete(self):
        """A complete call ended by a stop token other than its closer must not be
        dropped."""
        text = '<think>Plan</think><call:get_weather>{"city": "Paris"}'
        stopped = self._stopped_on_token(text, 2)
        cut_off = copy.deepcopy(stopped)
        cut_off["meta_info"]["finish_reason"] = {"type": "length", "length": 9}
        weather = [("get_weather", {"city": "Paris"})]
        for parser, tool_choice, output, expected in (
            ("beam", "required", stopped, weather),
            ("beam", "required", cut_off, []),
            ("response_template", "auto", stopped, []),
        ):
            self._use_delimited_response_template(parser, tool_call_parser=parser)
            for stream, incremental in ((False, False), (True, False), (True, True)):
                with self.subTest(
                    choice=tool_choice, stream=stream, incremental=incremental
                ):
                    self.assertEqual(
                        self._served(
                            output,
                            stream,
                            incremental=incremental,
                            tools=[_WEATHER_TOOL],
                            tool_choice=tool_choice,
                        ),
                        ("Plan", "", expected),
                    )

    def test_tool_call_is_parsed_under_delimited_template(self):
        """A call must not be lost when it ends on the tool closer that detokenization
        keeps."""
        for reasoning_parser, constraint in (
            (None, {"tool_choice": "required"}),
            ("beam", {"tool_choice": "required"}),
            ("beam", {"response_format": {"type": "json_object"}}),
        ):
            self._use_delimited_response_template(reasoning_parser)
            reasoning = "Check the forecast." if reasoning_parser else ""
            city = "a</call>b" if reasoning_parser else "Paris"
            call = "<call:get_weather>" + json.dumps({"city": city}) + "</call>"
            text = (f"<think>{reasoning}</think>" if reasoning else "") + call
            for stream in (False, True):
                with self.subTest(parser=reasoning_parser, stream=stream, **constraint):
                    self.assertEqual(
                        self._served(
                            self._stopped_on_token(text, 7),
                            stream,
                            tools=[_WEATHER_TOOL],
                            **constraint,
                        ),
                        (reasoning, "", [("get_weather", {"city": city})]),
                    )

    def test_kept_tool_closer_after_json_answer_is_trimmed(self):
        """A kept tool closer must not leak into a JSON answer, whichever increment
        brings it."""
        self._use_delimited_response_template("beam")
        output = self._stopped_on_token('<think>Plan</think><answer>{"a": 1}</call>', 7)
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(
                    self._served(
                        output,
                        stream,
                        tools=[_WEATHER_TOOL],
                        response_format={"type": "json_object"},
                    ),
                    ("Plan", '{"a": 1}', []),
                )

    def test_tool_markup_inside_an_answer_is_answer_data(self):
        """Tool markup inside a text or JSON answer must stay in the answer, never
        become a call, whether the opener arrives split or together with the
        answer and whether or not the reasoning is separated. A call instead of
        the answer stays a call."""
        self._use_delimited_response_template("beam")
        markup = '<call:get_weather>{"city": "Paris"}'
        payload = json.dumps({"note": markup + "</call>"})
        json_object = {"response_format": {"type": "json_object"}}
        call = self._stopped_on_token("<think>Plan</think>" + markup + "</call>", 7)
        for answer, response_format in (
            ("A call looks like " + markup + " and that is all.", {}),
            (payload, json_object),
        ):
            answered = "<think>Plan</think><answer>" + answer
            output = self._stopped_on_token(answered, 2)
            fields = {"tools": [_WEATHER_TOOL], **response_format}
            for separate in (True, False):
                reasoning = "Plan" if separate else ""
                cases = (
                    (output, (reasoning, answer if separate else answered, [])),
                    (
                        call,
                        (
                            reasoning,
                            "" if separate else "<think>Plan</think>",
                            [("get_weather", {"city": "Paris"})],
                        ),
                    ),
                )
                for served_output, expected in cases:
                    for stream, incremental in ((False, False), (True, True)):
                        with self.subTest(
                            text=served_output["text"],
                            separate=separate,
                            stream=stream,
                            incremental=incremental,
                        ):
                            served = self._served(
                                served_output,
                                stream,
                                incremental=incremental,
                                separate_reasoning=separate,
                                **fields,
                            )
                            self.assertEqual(served, expected)
        fields = {"tools": [_WEATHER_TOOL], **json_object}
        output = self._stopped_on_token("<think>Plan</think><answer>" + payload, 2)
        adapted, request = self._convert_rendered_as(
            "<assistant>", stream=True, **fields
        )
        self.assertEqual(
            self._chat_outcome(adapted, request, output),
            ([], "Plan", payload, ["stop"]),
        )

    def test_markup_inside_reasoning_is_reasoning(self):
        """Answer or call markup quoted inside the reasoning must neither end call
        parsing nor become a call, whether or not the reasoning is separated;
        unseparated output keeps the reasoning as it was written."""
        self._use_delimited_response_template("beam")
        call = '<call:get_weather>{"city": "Paris"}'
        quoted_answer = "<think>The marker is <answer>. Use the tool.</think>"
        quoted_call = "<think>Calls look like " + call + "</think><answer>Sunny."
        cases = (
            (
                self._stopped_on_token(quoted_answer + call + "</call>", 7),
                (
                    "The marker is <answer>. Use the tool.",
                    "",
                    [("get_weather", {"city": "Paris"})],
                ),
                ("", quoted_answer, [("get_weather", {"city": "Paris"})]),
            ),
            (
                self._stopped_on_token(quoted_call, 2),
                ("Calls look like " + call, "Sunny.", []),
                ("", quoted_call, []),
            ),
        )
        for output, separated, unseparated in cases:
            for separate, expected in ((True, separated), (False, unseparated)):
                for stream, incremental in ((False, False), (True, True)):
                    with self.subTest(
                        text=output["text"],
                        separate=separate,
                        stream=stream,
                        incremental=incremental,
                    ):
                        served = self._served(
                            output,
                            stream,
                            incremental=incremental,
                            tools=[_WEATHER_TOOL],
                            separate_reasoning=separate,
                        )
                        self.assertEqual(served, expected)

    def _served(
        self, output, stream, *, incremental=True, prompt="<assistant>", **fields
    ):
        output = copy.deepcopy(output)
        adapted, request = self._convert_rendered_as(prompt, stream=stream, **fields)
        if not stream:
            choice = self.chat._build_chat_response(request, [output], 0).choices[0]
            message = choice.message
            calls = [
                (call.function.name, json.loads(call.function.arguments))
                for call in message.tool_calls or []
            ]
            served = message.reasoning_content or "", message.content or "", calls
            finishes = [choice.finish_reason]
        else:

            async def generate():
                text = output["text"].removesuffix("</call>")
                unfinished = {**output["meta_info"], "finish_reason": None}
                for index, char in enumerate(text):
                    yield {
                        **output,
                        "text": char if incremental else text[: index + 1],
                        "meta_info": unfinished,
                    }
                yield {
                    **output,
                    "text": (
                        output["text"][len(text) :] if incremental else output["text"]
                    ),
                }

            self.tm.generate_request = Mock(return_value=generate())
            with get_context().override_server_args(
                incremental_streaming_output=incremental
            ):
                choices = [
                    choice
                    for chunk in self._parse_chunks(
                        self._run_chat_stream(adapted, request)
                    )
                    for choice in chunk.get("choices", [])
                ]
            deltas = [choice.get("delta") or {} for choice in choices]
            streamed = [
                call["function"]
                for delta in deltas
                for call in delta.get("tool_calls") or []
            ]
            name = "".join(call.get("name") or "" for call in streamed)
            arguments = "".join(call.get("arguments") or "" for call in streamed)
            served = (
                "".join(delta.get("reasoning_content") or "" for delta in deltas),
                "".join(delta.get("content") or "" for delta in deltas),
                [(name, json.loads(arguments))] if arguments else [],
            )
            finishes = [
                choice["finish_reason"]
                for choice in choices
                if choice.get("finish_reason")
            ]
        expected_finish = (
            "tool_calls" if served[2] else output["meta_info"]["finish_reason"]["type"]
        )
        self.assertEqual(finishes, [expected_finish])
        return served

    def test_markers_in_call_arguments_under_json_answer_stay_arguments(self):
        """Answer or thinking markers in call arguments must not open a region before a
        JSON answer."""
        self._use_delimited_response_template("beam")
        for city in ("<answer>Paris", "<think>Plan</think>"):
            call = "<call:get_weather>" + json.dumps({"city": city}) + "</call>"
            for text, reasoning in ((call, ""), ("<think>Hm</think>" + call, "Hm")):
                for stream in (False, True):
                    with self.subTest(text=text, stream=stream):
                        served = self._served(
                            self._stopped_on_token(text, 7),
                            stream,
                            tools=[_WEATHER_TOOL],
                            response_format={"type": "json_object"},
                        )

                        self.assertEqual(
                            served, (reasoning, "", [("get_weather", {"city": city})])
                        )

    def test_kept_tool_closer_after_answer_is_trimmed(self):
        """A kept tool closer that stopped an answer must not leak into its content."""
        self._use_delimited_response_template("beam")
        function = {**_WEATHER_TOOL["function"], "strict": True}
        answer = "<think>Hm</think><answer>Sunny.</call>"
        for text, no_stop_trim, served in (
            (answer, False, ("Hm", "Sunny.", [])),
            (answer, True, ("Hm", "Sunny.</call>", [])),
        ):
            for stream in (False, True):
                with self.subTest(text=text, no_stop_trim=no_stop_trim, stream=stream):
                    self.assertEqual(
                        self._served(
                            self._stopped_on_token(text, 7),
                            stream,
                            tools=[{**_WEATHER_TOOL, "function": function}],
                            no_stop_trim=no_stop_trim,
                        ),
                        served,
                    )

    def test_json_answer_keeps_the_answer_framing(self):
        """JSON output must not skip the answer opener or admit an answer closer after
        the JSON, while a forced tool array stays bare JSON."""
        self._use_delimited_response_template("beam")
        answer, call = '<answer>{"a": 1}', '<call:get_weather>{"city": "Paris"}</call>'
        for prompt, from_start, texts in (
            (
                "<assistant>",
                True,
                {
                    answer: False,
                    "<think>Plan</think>" + answer: True,
                    "<think>Plan</think>" + answer + "</answer>": False,
                    '<think>Plan</think><answer>{"a": "</answer>"}': True,
                    call: False,
                    "<answer>no": False,
                    '{"a": 1}': False,
                },
            ),
            (
                "<assistant><think>So",
                False,
                {answer: True, call: True, '{"a": 1}': False},
            ),
        ):
            adapted, _ = self._convert_rendered_as(
                prompt, tools=[_WEATHER_TOOL], response_format={"type": "json_object"}
            )
            params = adapted.sampling_params

            self.assertNotIn("json_schema", params)
            self.assertIs(
                get_request_reasoning_in_grammar(params.get("custom_params")),
                from_start,
            )
            grammar = Grammar.from_structural_tag(params["structural_tag"])
            for text, expected in texts.items():
                with self.subTest(prompt=prompt, text=text):
                    self.assertIs(_is_grammar_accept_string(grammar, text), expected)

        # A forced tool-call array is not an answer; a native call must not
        # replace it. No grammar writes this JSON dialect, so forced calls take
        # the array.
        fields = _DELIMITED_RESPONSE_TEMPLATE["fields"]
        self._use_delimited_response_template(
            "beam",
            {
                **_DELIMITED_RESPONSE_TEMPLATE,
                "fields": {
                    **fields,
                    "tool_calls": {
                        **fields["tool_calls"],
                        "content_args": {"unquoted_keys": True},
                    },
                },
            },
        )
        adapted, request = self._convert_rendered_as(
            "<assistant>", tools=[_WEATHER_TOOL], tool_choice="required"
        )

        self.assertNotIn("structural_tag", adapted.sampling_params)
        self.assertIn("json_schema", adapted.sampling_params)
        self.assertEqual(
            request._response_parser_grammar_start, GRAMMAR_AFTER_REASONING
        )

    def test_json_answer_admits_only_calls_the_tool_parser_reads(self):
        """Before a JSON answer, the grammar must not admit calls the tool parser cannot
        read, and calls must keep the strictness and count the tools ask for."""
        self._use_delimited_response_template("beam")
        strict = copy.deepcopy(_WEATHER_TOOL)
        strict["function"]["strict"] = True
        weather = {"tools": [_WEATHER_TOOL]}
        single = {"tools": [_WEATHER_TOOL], "parallel_tool_calls": False}
        call = '<call:get_weather>{"city": "Paris"}</call>'
        answer = '<answer>{"a": 1}'
        for parser, fields, text, admitted in (
            ("beam", weather, call, True),
            ("beam", weather, answer, True),
            ("hermes", weather, call, False),
            ("hermes", weather, answer, True),
            ("beam", {"tools": [strict]}, call, True),
            ("beam", {"tools": [strict]}, call.replace('"Paris"', "1"), False),
            ("beam", single, call, True),
            ("beam", single, call + call, False),
        ):
            self.chat.tool_call_parser = parser
            adapted, _ = self._convert_rendered_as(
                "<assistant>", response_format={"type": "json_object"}, **fields
            )
            grammar = Grammar.from_structural_tag(
                adapted.sampling_params["structural_tag"]
            )
            with self.subTest(parser=parser, fields=fields, text=text):
                self.assertIs(
                    _is_grammar_accept_string(grammar, "<think>Hm</think>" + text),
                    admitted,
                )

    def test_other_output_constraints_reject_constrained_automatic_calls(self):
        """A client grammar must not silently drop the strictness or count of the tag it
        replaces."""
        self._use_delimited_response_template("beam")
        strict = copy.deepcopy(_WEATHER_TOOL)
        strict["function"]["strict"] = True
        structural_tag = {
            "type": "structural_tag",
            "format": {"type": "regex", "pattern": ".*"},
        }
        for tool, fields in (
            (strict, {"regex": ".*"}),
            (_WEATHER_TOOL, {"parallel_tool_calls": False, "ebnf": 'root ::= "x"'}),
            (strict, {"response_format": structural_tag}),
        ):
            with self.subTest(fields=fields, strict=tool["function"].get("strict")):
                with self.assertRaisesRegex(ValueError, "another output constraint"):
                    self._convert_rendered_as("<assistant>", tools=[tool], **fields)

    def test_automatic_calls_need_a_grammar_from_the_message_start(self):
        """Grammar-held automatic calls must not go unenforced when output may skip the
        reasoning."""
        template = copy.deepcopy(_DELIMITED_RESPONSE_TEMPLATE)
        template["fields"]["thinking"] = {
            "open_pattern": r"<think>\s*",
            "close": "</think>",
        }
        self._use_delimited_response_template("beam", template)
        strict = {**_WEATHER_TOOL, "function": {**_WEATHER_TOOL["function"]}}
        strict["function"]["strict"] = True
        for prompt, rejected in (
            ("<assistant>", True),
            ("<assistant><think>So", False),
        ):
            with self.subTest(prompt=prompt):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "Weather?"}],
                    tools=[strict],
                )
                if rejected:
                    with self.assertRaisesRegex(ValueError, "skip the reasoning"):
                        self._convert_rendered_as(prompt, request)
                    continue
                adapted, _ = self._convert_rendered_as(prompt, request)
                self.assertIn("structural_tag", adapted.sampling_params)

    def _chat_outcome(self, adapted, request, output):
        """(calls, reasoning, content, finish reasons) as a client reconstructs them."""
        if not request.stream:
            choice = self.chat._build_chat_response(request, [output], 0).choices[0]
            calls = [
                (call.function.name, call.function.arguments)
                for call in choice.message.tool_calls or []
            ]
            return (
                calls,
                choice.message.reasoning_content or "",
                choice.message.content or "",
                [choice.finish_reason],
            )

        async def generate():
            yield output

        self.tm.generate_request = Mock(return_value=generate())
        choices = [
            choice
            for chunk in self._parse_chunks(self._run_chat_stream(adapted, request))
            for choice in chunk.get("choices", [])
        ]
        deltas = [choice.get("delta") or {} for choice in choices]
        calls: dict[int, list[str]] = {}
        for delta in deltas:
            for call in delta.get("tool_calls") or []:
                name, arguments = calls.setdefault(call["index"], ["", ""])
                calls[call["index"]] = [
                    name + (call["function"].get("name") or ""),
                    arguments + (call["function"].get("arguments") or ""),
                ]
        return (
            [tuple(calls[index]) for index in sorted(calls)],
            "".join(delta.get("reasoning_content") or "" for delta in deltas),
            "".join(delta.get("content") or "" for delta in deltas),
            [
                choice["finish_reason"]
                for choice in choices
                if choice.get("finish_reason")
            ],
        )

    def test_required_tool_json_is_parsed_under_delimited_template(self):
        """Required-tool JSON after the reasoning becomes the call, also when it
        ends on the tool closer that detokenization keeps."""
        payload = '[{"name": "get_weather", "parameters": {"city": "Paris"}}]'
        for reasoning_parser in (None, "response_template"):
            self._use_delimited_response_template(
                reasoning_parser, tool_call_parser="response_template"
            )
            reasoning = "Check the forecast." if reasoning_parser else ""
            text = (f"<think>{reasoning}</think>" if reasoning else "") + payload
            text += "</call>"
            for stream in (False, True):
                with self.subTest(reasoning_parser=reasoning_parser, stream=stream):
                    adapted, request = self._convert_rendered_as(
                        "<assistant>",
                        ChatCompletionRequest(
                            model="x",
                            messages=[{"role": "user", "content": "Weather?"}],
                            tools=[_WEATHER_TOOL],
                            tool_choice="required",
                            stream=stream,
                        ),
                    )
                    calls, got_reasoning, content, finish_reasons = self._chat_outcome(
                        adapted, request, self._stopped_on_token(text, 7)
                    )

                    ((name, arguments),) = calls
                    self.assertEqual(name, "get_weather")
                    self.assertEqual(json.loads(arguments), {"city": "Paris"})
                    self.assertEqual(got_reasoning, reasoning)
                    self.assertEqual(content, "")
                    self.assertEqual(finish_reasons, ["tool_calls"])

    def test_json_response_format_with_auto_tools_stays_content(self):
        """A JSON response format with automatic tools must return the JSON
        intact; template tool syntax inside its strings is never a call."""
        payload = '{"example": "<call:get_weather>{}</call>"}'
        for reasoning_parser in (None, "response_template"):
            self._use_delimited_response_template(
                reasoning_parser, tool_call_parser="response_template"
            )
            reasoning = "Plan" if reasoning_parser else ""
            text = (f"<think>{reasoning}</think>" if reasoning else "") + payload
            for stream in (False, True):
                with self.subTest(reasoning_parser=reasoning_parser, stream=stream):
                    adapted, request = self._convert_rendered_as(
                        "<assistant>",
                        ChatCompletionRequest(
                            model="x",
                            messages=[{"role": "user", "content": "Weather?"}],
                            tools=[_WEATHER_TOOL],
                            tool_choice="auto",
                            response_format={"type": "json_object"},
                            stream=stream,
                        ),
                    )
                    outcome = self._chat_outcome(
                        adapted, request, self._stopped_on_token(text, 2)
                    )

                    self.assertEqual(outcome, ([], reasoning, payload, ["stop"]))

    def test_native_output_under_other_constraints_is_parsed_by_the_template(self):
        """A structural tag, regex or EBNF can spell the template's own framing,
        so its content and a call ending on the kept tool closer still parse."""
        native = '<answer>Sunny</answer><call:get_weather>{"city": "Paris"}</call>'
        structural_tag = {
            "type": "structural_tag",
            "structures": [
                {
                    "begin": "<call:get_weather>",
                    "schema": _WEATHER_TOOL["function"]["parameters"],
                    "end": "</call>",
                }
            ],
            "triggers": ["<call:"],
        }
        regex = "<answer>[^<]+</answer><call:get_weather>[^<]+</call>"
        ebnf = 'root ::= "<answer>" [^<]+ "</answer><call:get_weather>" [^<]+ "</call>"'
        constraints = {
            "structural_tag": {"response_format": structural_tag},
            "regex": {"regex": regex},
            "ebnf": {"ebnf": ebnf},
        }
        self._use_delimited_response_template("beam")
        for name, fields in constraints.items():
            with self.subTest(name):
                _, request = self._convert_rendered_as(
                    "<assistant>", tools=[_WEATHER_TOOL], **fields
                )
                output = self._stopped_on_token("<think>Plan</think>" + native, 7)
                choice = self.chat._build_chat_response(request, [output], 0).choices[0]
                (call,) = choice.message.tool_calls
                self.assertEqual(
                    (choice.message.reasoning_content, choice.message.content),
                    ("Plan", "Sunny"),
                )
                self.assertEqual(
                    (call.function.name, json.loads(call.function.arguments)),
                    ("get_weather", {"city": "Paris"}),
                )
                self.assertEqual(choice.finish_reason, "tool_calls")

    def test_prompt_reuse_only_for_text_on_a_processor_free_model(self):
        self.tm.model_config.is_multimodal = True
        _use_chat_encoding(self.chat, None)
        self.template_manager.chat_template_name = None
        self.chat._tokenizer_auto_adds_specials = False
        self.chat._prompt_text_round_trip_is_lossy = False
        # (architecture, image_data, reuses the rendered token ids)
        cases = {
            "text only": ("LlamaForCausalLM", None, True),
            "media": ("LlamaForCausalLM", ["image"], False),
            "always-on processor": ("MossVLForConditionalGeneration", None, False),
        }
        for name, (architecture, image_data, reuses_ids) in cases.items():
            with self.subTest(name):
                self.tm.model_config.hf_config.architectures = [architecture]
                processed = MessageProcessingResult(
                    prompt="rendered prompt",
                    prompt_ids=[11, 22, 33],
                    image_data=image_data,
                    audio_data=None,
                    video_data=None,
                    modalities=[],
                    stop=[],
                )
                with patch.object(
                    self.chat, "_process_messages", return_value=processed
                ):
                    adapted, _ = self.chat._convert_to_internal_request(self.basic_req)
                if reuses_ids:
                    self.assertEqual(adapted.input_ids, [11, 22, 33])
                    self.assertIsNone(adapted.text)
                else:
                    self.assertEqual(adapted.text, "rendered prompt")
                    self.assertIsNone(adapted.input_ids)

    def test_chat_applies_pd_header_overrides(self):
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            rid="body-rid",
            routed_dp_rank=3,
            disagg_prefill_dp_rank=4,
            priority=5,
        )
        self.fastapi_request.headers = {
            "x-override-rid": "header-rid",
            "x-override-bootstrap-host": "header-host",
            "x-override-bootstrap-port": "8998",
            "x-override-bootstrap-room": "456",
            "x-override-conversation-id": "conversation-1",
            "x-override-routed-dp-rank": "6",
            "x-override-disagg-prefill-dp-rank": "7",
            "x-override-priority": "8",
        }
        body = request.model_dump()

        processed_messages = MessageProcessingResult(
            "Test prompt", [1, 2, 3], None, None, [], [], None
        )
        with (
            envs.SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES.override(True),
            patch.object(
                self.chat, "_process_messages", return_value=processed_messages
            ),
        ):
            response = get_or_create_event_loop().run_until_complete(
                self.chat.handle_request(request, self.fastapi_request)
            )

        self.assertEqual(response.choices[0].message.content, "Test response")
        adapted_request = self.tm.generate_request.call_args.args[0]
        self.assertEqual(adapted_request.bootstrap_room, 456)
        self.assertEqual(adapted_request.bootstrap_host, "header-host")
        self.assertEqual(adapted_request.bootstrap_port, 8998)
        self.assertEqual(adapted_request.rid, "header-rid")
        self.assertEqual(adapted_request.conversation_id, "conversation-1")
        self.assertEqual(adapted_request.routed_dp_rank, 6)
        self.assertEqual(adapted_request.disagg_prefill_dp_rank, 7)
        self.assertEqual(adapted_request.priority, 8)
        self.assertEqual(request.model_dump(), body)
        self.assertFalse(hasattr(request, "conversation_id"))

    def test_convert_to_internal_request_rejects_stream_token_ids(self):
        for field in ("return_prompt_token_ids", "return_token_ids"):
            req = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Hi?"}],
                stream=True,
                **{field: True},
            )
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.chat._convert_to_internal_request(req, self.fastapi_request)

    def test_validate_request_rejects_sampling_mask_without_meta_info(self):
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            return_sampling_mask=True,
        )

        self.assertEqual(
            self.chat._validate_request(req),
            "return_sampling_mask requires return_meta_info=true.",
        )

    def test_validate_request_bounds_top_logprobs_to_vocab(self):
        """top_logprobs outside [0, vocab_size] must be a 400, not a topk that
        kills the scheduler."""
        for top_logprobs, ok in ((32001, False), (0, True), (32000, True)):
            with self.subTest(top_logprobs=top_logprobs):
                req = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "Hi?"}],
                    logprobs=True,
                    top_logprobs=top_logprobs,
                )
                error = self.chat._validate_request(req)
                if ok:
                    self.assertIsNone(error)
                else:
                    self.assertEqual(
                        error,
                        f"top_logprobs must be in [0, 32000], got {top_logprobs}.",
                    )

    def test_validate_request_rejects_flat_output_top_logprobs_without_meta_info(
        self,
    ):
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            logprobs=True,
            top_logprobs=2,
            return_flat_raw_output_top_logprobs=True,
        )

        self.assertEqual(
            self.chat._validate_request(req),
            "return_flat_raw_output_top_logprobs requires return_meta_info=true.",
        )

    def test_convert_to_internal_request_flat_output_top_logprobs_default_to_b64(self):
        self.tm.tokenizer = None
        # (request flags, expected flat output, expected b64)
        cases = (
            ({"return_flat_raw_output_top_logprobs": True}, True, True),
            (
                {
                    "return_flat_raw_output_top_logprobs": True,
                    "return_flat_raw_top_logprobs_b64": False,
                },
                True,
                False,
            ),
            ({}, False, False),
        )
        for flags, flat, b64 in cases:
            req = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Hi?"}],
                input_ids=[101, 102, 103],
                logprobs=True,
                top_logprobs=2,
                return_meta_info=True,
                **flags,
            )
            with self.subTest(flags=flags):
                adapted, _ = self.chat._convert_to_internal_request(
                    req, self.fastapi_request
                )
                # The b64 default must not trip GenerateReqInput validation.
                adapted.normalize_batch_and_arguments()

                self.assertEqual(adapted.top_logprobs_num, 2)
                self.assertEqual(adapted.return_flat_raw_output_top_logprobs, flat)
                self.assertEqual(adapted.return_flat_raw_top_logprobs_b64, b64)

    def test_convert_to_internal_request_internal_content_needs_selected_logprobs(
        self,
    ):
        """include_internal_content turns on the selected logprob only; a
        client's own logprobs request keeps its top-k and token text."""
        _use_chat_encoding(self.chat, "kimi_k3")
        # (logprobs, top_logprobs, internal content) ->
        # (return_logprob, top_logprobs_num, return_text_in_logprobs)
        cases = (
            (False, None, True, (True, 0, False)),
            (False, 5, True, (True, 0, False)),
            (True, 3, True, (True, 3, True)),
            (False, None, False, (False, 0, True)),
            (True, 3, False, (True, 3, True)),
        )
        for logprobs, top_logprobs, internal, expected in cases:
            kwargs = {}
            if top_logprobs is not None:
                kwargs["top_logprobs"] = top_logprobs
            if internal:
                kwargs["stream_options"] = {"include_internal_content": True}
            req = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Hi?"}],
                input_ids=[101, 102, 103],
                stream=True,
                logprobs=logprobs,
                **kwargs,
            )
            with self.subTest(
                logprobs=logprobs, top_logprobs=top_logprobs, internal=internal
            ):
                adapted, _ = self.chat._convert_to_internal_request(
                    req, self.fastapi_request
                )
                self.assertEqual(
                    (
                        adapted.return_logprob,
                        adapted.top_logprobs_num,
                        adapted.return_text_in_logprobs,
                    ),
                    expected,
                )

    def test_convert_to_internal_request_rejects_stream_return_meta_info(self):
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            stream=True,
            return_meta_info=True,
        )

        with self.assertRaisesRegex(
            ValueError, "return_meta_info is not supported with streaming"
        ):
            self.chat._convert_to_internal_request(req, self.fastapi_request)

    def test_convert_to_internal_request_input_ids_bypasses_template(self):
        self.tm.tokenizer = None
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            input_ids=[101, 102, 103],
            stop=["STOP"],
            return_prompt_token_ids=True,
            cache_salt="tenant-a",
            extra_key="classification",
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            adapted, processed = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )

        self.assertEqual(processed, req)
        self.assertEqual(adapted.input_ids, [101, 102, 103])
        self.assertTrue(adapted.return_prompt_token_ids)
        self.assertEqual(adapted.sampling_params["stop"], ["STOP"])
        self.assertEqual(adapted.cache_salt, "tenant-a")
        self.assertEqual(adapted.extra_key, "classification")
        conv_mock.assert_not_called()

    def test_kimi_k3_usage_excludes_assistant_generation_stub(self):
        _use_chat_encoding(self.chat, "kimi_k3")
        ret = [
            {
                "text": "Answer",
                "meta_info": {
                    "id": "chatcmpl-kimi-k3-usage",
                    "prompt_tokens": 2075,
                    "completion_tokens": 1,
                    "cached_tokens": 0,
                    "image_tokens": 2035,
                    "finish_reason": {"type": "stop", "matched": None},
                    "weight_version": "default",
                },
            }
        ]

        response = self.chat._build_chat_response(self.basic_req, ret, created=123)

        self.assertEqual(response.usage.prompt_tokens, 2072)
        self.assertEqual(response.usage.completion_tokens, 1)
        self.assertEqual(response.usage.total_tokens, 2073)
        dumped_details = response.usage.model_dump()["prompt_tokens_details"]
        self.assertNotIn("image_tokens", dumped_details)
        self.assertEqual(dumped_details["cached_tokens"], 0)

    def test_kimi_tool_call_keeps_default_reasoning(self):
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=True
        )
        self.tm.server_args.reasoning_parser = "kimi_k2"
        self.tm.server_args.tool_call_parser = "kimi_k2"
        self.chat.reasoning_parser = "kimi_k2"
        self.chat.tool_call_parser = "kimi_k2"

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}},
                        },
                    },
                }
            ],
            tool_choice="required",
        )

        with patch.object(self.chat, "_process_messages") as proc_mock:
            proc_mock.return_value = MessageProcessingResult(
                "",
                [1, 2, 3],
                None,
                None,
                [],
                [],
                None,
                require_reasoning=True,
            )

            adapted, _ = self.chat._convert_to_internal_request(req)

        self.assertTrue(adapted.require_reasoning)

    def test_process_messages_records_template_reasoning_state(self):
        self.chat.default_chat_template_kwargs = {"thinking": True}
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=False
        )
        self.chat.reasoning_parser = "deepseek-v3"
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )
        rendered = MessageProcessingResult(
            prompt="prompt",
            prompt_ids=[1, 2, 3],
            image_data=None,
            audio_data=None,
            video_data=None,
            modalities=[],
            stop=[],
        )

        with patch.object(
            self.chat, "_apply_conversation_template", return_value=rendered
        ):
            processed = self.chat._process_messages(request, is_multimodal=False)

        self.assertTrue(processed.require_reasoning)

    def test_kimi_tool_call_respects_explicit_reasoning_disable(self):
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=True
        )
        self.tm.server_args.reasoning_parser = "kimi_k2"
        self.tm.server_args.tool_call_parser = "kimi_k2"
        self.chat.reasoning_parser = "kimi_k2"
        self.chat.tool_call_parser = "kimi_k2"

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}},
                        },
                    },
                }
            ],
            tool_choice="required",
            chat_template_kwargs={"thinking": False},
        )

        with patch.object(self.chat, "_process_messages") as proc_mock:
            proc_mock.return_value = MessageProcessingResult(
                "",
                [1, 2, 3],
                None,
                None,
                [],
                [],
                None,
            )

            adapted, _ = self.chat._convert_to_internal_request(req)

        self.assertFalse(adapted.require_reasoning)

    def test_default_chat_template_kwargs_applied_when_request_unset(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        self.chat.default_chat_template_kwargs = {"enable_thinking": False}

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )

        self.chat._process_messages(req, is_multimodal=False)

        kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
        self.assertIs(kwargs["enable_thinking"], False)

    def test_default_chat_template_kwargs_overridden_per_request(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        self.chat.default_chat_template_kwargs = {"enable_thinking": False}

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            chat_template_kwargs={"enable_thinking": True},
        )

        self.chat._process_messages(req, is_multimodal=False)

        kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
        self.assertIs(kwargs["enable_thinking"], True)

    def test_default_chat_template_kwargs_mirrors_reasoning_effort(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        self.chat.default_chat_template_kwargs = {"reasoning_effort": "high"}

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )

        self.chat._process_messages(req, is_multimodal=False)

        self.assertEqual(req.reasoning_effort, "high")

    def test_hunyuan_default_reasoning_effort_is_normalized_for_template(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            special_case="hunyuan_effort"
        )
        self.chat.reasoning_parser = "hunyuan"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]

        cases = [
            ("none", None, "no_think"),
            ("none", "xhigh", "high"),
        ]
        for default_effort, request_effort, normalized_effort in cases:
            with self.subTest(
                default_effort=default_effort, request_effort=request_effort
            ):
                self.chat.default_chat_template_kwargs = {
                    "reasoning_effort": default_effort
                }
                req = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "What is 2+2?"}],
                    reasoning_effort=request_effort,
                )

                self.chat._process_messages(req, is_multimodal=False)

                kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
                self.assertEqual(req.reasoning_effort, normalized_effort)
                self.assertEqual(kwargs["reasoning_effort"], normalized_effort)
                self.assertNotIn("reasoning_effort", req.chat_template_kwargs)

    def test_hunyuan_reasoning_effort_precedence_survives_conversion(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            special_case="hunyuan_effort"
        )
        self.chat.reasoning_parser = "hunyuan"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]

        cases = [
            ("xhigh", "none", "high"),
            (None, "no_think", "no_think"),
        ]
        for request_effort, template_effort, normalized_effort in cases:
            with self.subTest(
                request_effort=request_effort, template_effort=template_effort
            ):
                req = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "What is 2+2?"}],
                    reasoning_effort=request_effort,
                    chat_template_kwargs={"reasoning_effort": template_effort},
                )

                self.chat._convert_to_internal_request(req)

                kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
                self.assertEqual(req.reasoning_effort, normalized_effort)
                self.assertEqual(kwargs["reasoning_effort"], normalized_effort)
                self.assertNotIn("reasoning_effort", req.chat_template_kwargs)

    def test_non_hunyuan_default_reasoning_effort_is_unchanged(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        self.chat.default_chat_template_kwargs = {"reasoning_effort": "medium"}
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )

        self.chat._process_messages(req, is_multimodal=False)

        kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
        self.assertEqual(req.reasoning_effort, "medium")
        self.assertEqual(kwargs["reasoning_effort"], "medium")
        self.assertEqual(req.chat_template_kwargs["reasoning_effort"], "medium")

    def test_k2_selected_terminator_reaches_sampling_params(self):
        self.tm._config_overrides["reasoning_parser"] = "k2_horizon"
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        self.tm.tokenizer.encode.side_effect = lambda text, **_: (
            [8, 9] if text == "</ifm|think_fast>" else [1, 2, 3]
        )
        req = ChatCompletionRequest(
            model="IFM/K2-Horizon-7B",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs={"reasoning_effort": "medium"},
        )

        processed = self.chat._process_messages(req, is_multimodal=False)
        self.assertEqual(processed.reasoning_end_token_ids, [8, 9])

        with patch.object(self.chat, "_process_messages", return_value=processed):
            adapted, _ = self.chat._convert_to_internal_request(req)
        self.assertEqual(
            adapted.sampling_params["custom_params"][
                REQUEST_REASONING_END_TOKEN_IDS_KEY
            ],
            [8, 9],
        )

    def test_template_tool_call_grammar_covers_skipped_reasoning(self):
        """Output from the message start must open with the reasoning, and calls
        after it take the tool-call grammar."""
        self.tm._config_overrides.update(
            {"reasoning_parser": "beam", "tool_call_parser": "beam"}
        )
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        call = (
            " to=get_weather<|channel|>analysis <|constrain|>xml<|message|>"
            '<rfl:parameter name="city">\nParis\n</rfl:parameter>'
        )
        full_call = "<|start|>assistant" + call
        thought = "<|channel|>analysis<|message|>Plan<|end|>"
        for prompt, from_start, texts in (
            (
                "<|start|>assistant",
                True,
                {call: False, thought + full_call: True, " " + "Paris": False},
            ),
            (
                "<|start|>assistant<|channel|>analysis<|message|>So",
                False,
                # The reasoning closer already wrote <|start|>assistant.
                {call: True, full_call: False},
            ),
        ):
            with self.subTest(prompt=prompt):
                adapted, _ = self._convert_rendered_as(
                    prompt,
                    ChatCompletionRequest(
                        model="x",
                        messages=[{"role": "user", "content": "hi"}],
                        tools=[_WEATHER_TOOL],
                        tool_choice="required",
                    ),
                )
                params = adapted.sampling_params

                self.assertIs(adapted.require_reasoning, True)
                self.assertIs(
                    get_request_reasoning_in_grammar(params.get("custom_params")),
                    from_start,
                )
                grammar = Grammar.from_structural_tag(params["structural_tag"])
                for text, expected in texts.items():
                    self.assertIs(
                        _is_grammar_accept_string(grammar, text), expected, text
                    )

    def test_muse_template_states_the_json_format_or_the_answer_goes_unframed(self):
        """Only Muse's frame, which leaves the model to learn the format from the
        template, passes response_format to it; a template that does not read it
        keeps main's unframed grammar instead of a frame the model was not told."""
        self.template_manager.chat_template_name = None
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_object"},
        )
        for parser, template, passes_format, frame in (
            ("muse", "{{ response_format }}", True, None),
            ("muse", "{{ messages }}", True, ANSWER_FRAME_OFF),
            ("qwen3", "{{ response_format }}", False, None),
        ):
            with self.subTest(parser=parser, template=template):
                self.tm._config_overrides["reasoning_parser"] = parser
                self.tm.tokenizer.chat_template = template
                self.chat = OpenAIServingChat(self.tm, self.template_manager)

                self.chat._process_messages(req, is_multimodal=False)
                kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
                self.assertIs("response_format" in kwargs, passes_format)

                adapted, _ = self._convert_rendered_as("<|start|>assistant", req)
                custom_params = adapted.sampling_params.get("custom_params")
                self.assertEqual(get_request_answer_frame(custom_params), frame)

    def test_template_turn_grammar_frames_unconstrained_turns(self):
        """Beam holds every turn nothing else constrains to the template's framing,
        opening with the reasoning; other template parsers leave it unconstrained."""
        self.tm._config_overrides.update(
            {"reasoning_parser": "beam", "tool_call_parser": "beam"}
        )
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        thought = "<|channel|>analysis<|message|>Plan<|end|>"
        answer = "<|start|>assistant<|channel|>final<|message|>Sunny<|return|>"
        call = (
            "<|start|>assistant to=get_weather<|channel|>analysis <|constrain|>xml"
            '<|message|><rfl:parameter name="city">\nParis\n</rfl:parameter><|call|>'
        )
        for fields, calls in (
            ({}, False),
            ({"tools": [_WEATHER_TOOL], "tool_choice": "none"}, False),
            ({"tools": [_WEATHER_TOOL]}, True),
        ):
            with self.subTest(fields=fields):
                adapted, _ = self._convert_rendered_as("<|start|>assistant", **fields)
                grammar = Grammar.from_structural_tag(
                    adapted.sampling_params["structural_tag"]
                )
                self.assertTrue(_is_grammar_accept_string(grammar, thought + answer))
                self.assertIs(_is_grammar_accept_string(grammar, thought + call), calls)
                self.assertFalse(_is_grammar_accept_string(grammar, answer))
                self.assertFalse(_is_grammar_accept_string(grammar, "Sunny"))

        adapted, _ = self._convert_rendered_as(
            "<|start|>assistant", tools=[_WEATHER_TOOL], regex=".*"
        )
        self.assertNotIn("structural_tag", adapted.sampling_params)
        with envs.SGLANG_ENABLE_RESPONSE_TEMPLATE_TURN_GRAMMAR.override(False):
            adapted, _ = self._convert_rendered_as("<|start|>assistant")
        self.assertNotIn("structural_tag", adapted.sampling_params)
        self.tm._config_overrides["grammar_backend"] = "llguidance"
        adapted, _ = self._convert_rendered_as("<|start|>assistant")
        self.assertNotIn("structural_tag", adapted.sampling_params)
        del self.tm._config_overrides["grammar_backend"]

        self._use_delimited_response_template(
            "response_template", tool_call_parser="response_template"
        )
        adapted, _ = self._convert_rendered_as("<assistant>", tools=[_WEATHER_TOOL])
        self.assertNotIn("structural_tag", adapted.sampling_params)

    def test_template_turn_grammar_continues_the_final_answer(self):
        """A continued final message resumes inside the answer, whose grammar
        covers only the rest of it."""
        self.tm._config_overrides.update(
            {"reasoning_parser": "beam", "tool_call_parser": "beam"}
        )
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        tokenizer = self.tm.tokenizer
        tokenizer.encode.side_effect = lambda text, **_: [text]
        for prompt, resumed in (
            ("<|start|>assistant", "<|channel|>final<|message|>The capital is "),
            ("<|start|>assistant<|channel|>analysis<|message|>", "The capital is "),
        ):
            with self.subTest(prompt=prompt):
                tokenizer.decode.return_value = prompt
                self.assertEqual(
                    self.chat._append_assistant_prefix_to_prompt_ids(
                        [0], "The capital is "
                    ),
                    [0, resumed],
                )

        prompt = "<|start|>assistant<|channel|>final<|message|>The capital is "
        continued = {
            "messages": [
                {"role": "user", "content": "Capital?"},
                {"role": "assistant", "content": "The capital is "},
            ],
            "continue_final_message": True,
        }
        adapted, _ = self._convert_rendered_as(prompt, **continued)
        grammar = Grammar.from_structural_tag(adapted.sampling_params["structural_tag"])
        self.assertFalse(adapted.require_reasoning)
        self.assertTrue(_is_grammar_accept_string(grammar, "Paris.<|return|>"))
        self.assertFalse(
            _is_grammar_accept_string(
                grammar, "Paris.<|end|><|start|>assistant<|channel|>final<|message|>"
            )
        )
        # With tools, the rest of the answer is still served as generated.
        for separate in (True, False):
            for stream, incremental in ((False, False), (True, True)):
                with self.subTest(
                    separate=separate, stream=stream, incremental=incremental
                ):
                    served = self._served(
                        self._stopped_on_token("Paris.", 2),
                        stream,
                        incremental=incremental,
                        prompt=prompt,
                        tools=[_WEATHER_TOOL],
                        separate_reasoning=separate,
                        **continued,
                    )
                    self.assertEqual(served, ("", "Paris.", []))

    def test_kimi_tool_call_keeps_template_default_thinking(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=True
        )
        self.tm.server_args.reasoning_parser = "kimi_k2"
        self.tm.server_args.tool_call_parser = "kimi_k2"
        self.chat.reasoning_parser = "kimi_k2"
        self.chat.tool_call_parser = "kimi_k2"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}},
                        },
                    },
                }
            ],
            tool_choice="required",
        )

        self.chat._process_messages(req, is_multimodal=False)

        kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
        self.assertNotIn("thinking", kwargs)

    def test_kimi_tool_call_keeps_explicit_template_thinking(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=True
        )
        self.tm.server_args.reasoning_parser = "kimi_k2"
        self.tm.server_args.tool_call_parser = "kimi_k2"
        self.chat.reasoning_parser = "kimi_k2"
        self.chat.tool_call_parser = "kimi_k2"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}},
                        },
                    },
                }
            ],
            tool_choice="required",
            chat_template_kwargs={"thinking": True},
        )

        self.chat._process_messages(req, is_multimodal=False)

        kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
        self.assertTrue(kwargs["thinking"])

    def test_kimi_tool_call_keeps_explicit_template_thinking_false(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=True
        )
        self.tm.server_args.reasoning_parser = "kimi_k2"
        self.tm.server_args.tool_call_parser = "kimi_k2"
        self.chat.reasoning_parser = "kimi_k2"
        self.chat.tool_call_parser = "kimi_k2"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}},
                        },
                    },
                }
            ],
            tool_choice="required",
            chat_template_kwargs={"thinking": False},
        )

        self.chat._process_messages(req, is_multimodal=False)

        kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
        self.assertFalse(kwargs["thinking"])

    def test_jinja_uses_openai_tool_schema_first(self):
        """Ensure Jinja chat templates receive OpenAI-shaped tools by default."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "description": "Add two numbers.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "integer"},
                            },
                            "required": ["a", "b"],
                        },
                    },
                }
            ],
        )

        self.chat._process_messages(req, is_multimodal=False)

        expected_tools = [tool.model_dump() for tool in req.tools]
        kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
        self.assertEqual(kwargs["tools"], expected_tools)

    def test_glm47_without_tools_has_no_tool_call_constraint(self):
        """A plain GLM47 chat must not get the full-assistant EBNF: its
        terminal state finishes the request even under ignore_eos."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        self.chat.tool_call_parser = "glm47"

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )

        processed = self.chat._process_messages(req, is_multimodal=False)

        self.assertIsNone(processed.tool_call_constraint)

    def test_jinja_tool_schema_fallback_to_flat_function(self):
        """Fallback to function-only schema when template rejects OpenAI wrapper."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "description": "Add two numbers.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "integer"},
                            },
                            "required": ["a", "b"],
                        },
                    },
                }
            ],
        )

        self.tm.tokenizer.apply_chat_template.side_effect = [
            RuntimeError("template expects flat tools format"),
            [1, 2, 3],
        ]

        self.chat._process_messages(req, is_multimodal=False)

        first_tools = self.tm.tokenizer.apply_chat_template.call_args_list[0].kwargs[
            "tools"
        ]
        second_tools = self.tm.tokenizer.apply_chat_template.call_args_list[1].kwargs[
            "tools"
        ]
        self.assertEqual(first_tools, [tool.model_dump() for tool in req.tools])
        self.assertEqual(
            second_tools, [tool.function.model_dump() for tool in req.tools]
        )

    def test_glm47_constraint_includes_message_tools(self):
        """Constrain every active message tool, but none when tool use is disabled.

        A terminal GLM47 grammar on ``tool_choice="none"`` ends generation early,
        while omitting message-scoped tools rejects otherwise valid tool calls.
        """
        import xgrammar as xgr

        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.chat.tool_call_parser = "glm47"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo(
                [bytes([i]) for i in range(256)], vocab_type=xgr.VocabType.RAW
            ),
            max_threads=1,
        )
        message_tool = {
            "type": "function",
            "function": {"name": "message_tool", "parameters": {"type": "object"}},
        }
        top_level_tool = {
            "type": "function",
            "function": {"name": "top_level_tool", "parameters": {"type": "object"}},
        }
        named = ToolChoice(function=ToolChoiceFuncName(name="message_tool"))
        for role in ("system", "developer"):
            for tools in (None, [], [top_level_tool]):
                for choice in ("auto", "required", named, "none"):
                    with self.subTest(role=role, tools=tools, choice=choice):
                        request = ChatCompletionRequest(
                            model="x",
                            messages=[
                                {"role": role, "content": "", "tools": [message_tool]},
                                {"role": "user", "content": "Use message_tool."},
                            ],
                            tools=tools,
                            tool_choice=choice,
                            chat_template_kwargs={"enable_thinking": False},
                        )
                        result = self.chat._process_messages(
                            request, is_multimodal=False
                        )
                        if choice == "none":
                            self.assertIsNone(result.tool_call_constraint)
                            continue
                        self.assertIsNotNone(result.tool_call_constraint)
                        kind, ebnf = result.tool_call_constraint
                        self.assertEqual(kind, "full_assistant_ebnf")
                        grammar = compiler.compile_grammar(xgr.Grammar.from_ebnf(ebnf))
                        for name, allowed in (
                            ("message_tool", True),
                            ("top_level_tool", bool(tools) and choice != named),
                            ("unknown_tool", False),
                        ):
                            matcher = xgr.GrammarMatcher(grammar)
                            accepted = (
                                matcher.accept_string(f"<tool_call>{name}</tool_call>")
                                and matcher.is_completed()
                            )
                            self.assertEqual(accepted, allowed, name)

    def test_xgrammar_tag_omits_reasoning_when_parser_owns_it(self):
        """ReasonerGrammarBackend owns the thinking prefix when a parser is set."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=True
        )
        self.tm.server_args.reasoning_parser = "kimi_k2"
        self.tm.server_args.tool_call_parser = "kimi_k2"
        self.chat.reasoning_parser = "kimi_k2"
        self.chat.tool_call_parser = "kimi_k2"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "integer"},
                            },
                            "required": ["a", "b"],
                        },
                        "strict": True,
                    },
                }
            ],
            tool_choice="required",
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
        ) as parser_cls:
            parser_cls.ToolCallParserEnum = FunctionCallParser.ToolCallParserEnum
            parser = parser_cls.return_value
            parser.get_structure_constraint.return_value = ("structural_tag", "tag")

            self.chat._process_messages(req, is_multimodal=False)

            parser.get_structure_constraint.assert_called_once()
            self.assertFalse(
                parser.get_structure_constraint.call_args.kwargs["thinking_mode"]
            )

    def test_kimi_k3_constraint_failure_keeps_native_stop_format(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        _use_chat_encoding(self.chat, "kimi_k3")
        self.chat.tool_call_parser = "kimi_k3"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
                "strict": True,
            },
        }

        cases = (
            (None, [TOOLS_CLOSE]),
            ("USER_STOP", ["USER_STOP", TOOLS_CLOSE]),
            (["USER_STOP"], ["USER_STOP", TOOLS_CLOSE]),
            ([TOOLS_CLOSE], [TOOLS_CLOSE]),
        )
        for request_stop, expected in cases:
            with (
                self.subTest(request_stop=request_stop),
                patch(
                    "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
                ) as parser_cls,
            ):
                parser_cls.ToolCallParserEnum = FunctionCallParser.ToolCallParserEnum
                parser = parser_cls.return_value
                parser.detector.eot_token = TOOLS_CLOSE
                parser.detector.parses_required_natively.return_value = False
                parser.get_structure_constraint.return_value = None
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "Weather in Paris?"}],
                    tools=[tool],
                    tool_choice="required",
                    stop=request_stop,
                )
                request._kimi_k3_canonical_parameters = [tool["function"]["parameters"]]
                original_stop = (
                    list(request.stop)
                    if isinstance(request.stop, list)
                    else request.stop
                )

                result = self.chat._process_messages(request, is_multimodal=False)

                self.assertEqual(result.stop, expected)
                self.assertEqual(request.stop, original_stop)
                self.assertIsNone(result.tool_call_constraint)

    def test_kimi_k3_tool_call_stop_is_scoped_to_active_tools(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        _use_chat_encoding(self.chat, "kimi_k3")
        self.chat.tool_call_parser = "kimi_k3"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            tool_choice="none",
        )

        result = self.chat._process_messages(request, is_multimodal=False)

        self.assertIsNone(result.stop)

    @unittest.skipUnless(walle_installed(), "walle is not installed")
    def test_kimi_k3_strict_tool_schema_without_finite_instance_is_rejected(self):
        """The Kimi Vendor Verifier expects a 400 naming the schema when a tool's
        required $ref never terminates, regardless of strict."""
        _use_chat_encoding(self.chat, "kimi_k3")
        recursive = {
            "type": "object",
            "properties": {"node": {"$ref": "#/$defs/N"}},
            "required": ["node"],
            "$defs": {
                "N": {
                    "type": "object",
                    "properties": {"next": {"$ref": "#/$defs/N"}},
                    "required": ["next"],
                }
            },
        }
        aliases = {f"d{i}": {"$ref": f"#/$defs/d{i + 1}"} for i in range(3000)}
        aliases["d3000"] = {"type": "string"}
        deep_alias_chain = {
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/d0"}},
            "required": ["a"],
            "$defs": aliases,
        }

        def validate(parameters, strict):
            function = {"name": "f", "parameters": parameters, "strict": strict}
            request = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Hi?"}],
                tools=[{"type": "function", "function": function}],
            )
            return self.chat._validate_request(request) or run_on_tool_schema_loop(
                self.chat._resolve_kimi_k3_tool_schemas(request)
            )

        for strict in (True, False):
            self.assertIn(
                "tools.function.parameters is not a valid",
                validate(parameters=recursive, strict=strict),
            )
        # Deeper than the interpreter stack: served, not a 500.
        self.assertIsNone(validate(parameters=deep_alias_chain, strict=True))

    def test_kimi_k3_tool_choice_none_forbids_tools_section(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        _use_chat_encoding(self.chat, "kimi_k3")
        self.chat.tool_call_parser = "kimi_k3"
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            tool_choice="none",
        )

        result = self.chat._process_messages(request, is_multimodal=False)

        constraint_type, tag = result.tool_call_constraint
        self.assertEqual(constraint_type, "structural_tag")
        self.assertIn(
            tag.model_dump_json(),
            {
                get_kimik3_structural_tag(
                    [], tool_choice="none", thinking_mode=m
                ).model_dump_json()
                for m in (False, True)
            },
        )

    def test_dsv_tool_choice_none_omits_tools_from_prompt(self):
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"
        tool = {
            "type": "function",
            "function": {
                "name": "calculator",
                "parameters": {"type": "object"},
            },
        }

        self.chat.chat_encoding_spec = "dsv32"
        for tool_choice, expects_tools in (("none", False), ("auto", True)):
            with self.subTest(tool_choice=tool_choice):
                self.tm.tokenizer.encode.reset_mock()
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "Solve 100 / 7."}],
                    tools=[tool],
                    tool_choice=tool_choice,
                )

                self.chat._process_messages(request, is_multimodal=False)

                prompt = self.tm.tokenizer.encode.call_args.args[0]
                self.assertEqual("calculator" in prompt, expects_tools)

    def test_kimi_k3_encoder_receives_wire_request_fields(self):
        self.template_manager.chat_template_name = None
        _use_chat_encoding(self.chat, "kimi_k3")
        self.tm.model_config.is_multimodal = True
        self.tm.tokenizer.apply_chat_template.return_value = [7, 8, 9]
        tool = {
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {"type": "object"},
            },
        }
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {
                    "role": "developer",
                    "content": "<|kimi_image_placeholder|>",
                },
                # Tools ride on their own content-less message: the K3 encoder
                # renders a tools-carrying system message as a tool declaration
                # and drops its content, so the two cannot share one message.
                {"role": "developer", "content": "", "tools": [tool]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Explain <|kimi_image_placeholder|>",
                        },
                        {"type": "image_url", "image_url": {"url": "image-1"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "Inspect <|kimi_image_placeholder|>",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "inspect",
                                "arguments": {
                                    "source": "<|kimi_image_placeholder|>",
                                    "nested": ["<|kimi_image_placeholder|>"],
                                },
                            },
                        }
                    ],
                },
            ],
            tools=[tool],
            tool_choice="required",
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object"},
                    "strict": False,
                },
            },
        )

        result = self.chat._process_messages(request, is_multimodal=True)

        call = self.tm.tokenizer.apply_chat_template.call_args
        rendered_messages = call.args[0]
        self.assertEqual(rendered_messages[0]["role"], "system")
        self.assertEqual(
            rendered_messages[0]["content"], "<| kimi_image_placeholder |>"
        )
        self.assertNotIn("strict", rendered_messages[1]["tools"][0]["function"])
        self.assertEqual(
            rendered_messages[2]["content"][0]["text"],
            "Explain <| kimi_image_placeholder |>",
        )
        self.assertEqual(
            rendered_messages[3]["reasoning_content"],
            "Inspect <| kimi_image_placeholder |>",
        )
        self.assertEqual(
            rendered_messages[3]["tool_calls"][0]["function"]["arguments"],
            {
                "source": "<| kimi_image_placeholder |>",
                "nested": ["<| kimi_image_placeholder |>"],
            },
        )
        self.assertEqual(call.kwargs["image_prompts"], ["<|media_pad|>"])
        self.assertEqual(call.kwargs["tool_choice"], "required")
        self.assertNotIn("strict", call.kwargs["tools"][0]["function"])
        self.assertEqual(
            call.kwargs["response_format"]["json_schema"]["schema"],
            {"type": "object"},
        )
        self.assertNotIn("schema_", call.kwargs["response_format"]["json_schema"])
        self.assertEqual(result.prompt_ids, [7, 8, 9])
        self.assertEqual(result.image_data[0].url, "image-1")

    def test_kimi_k3_encoder_receives_user_message_name(self):
        """A user message's `name` reaches the K3 encoder, which renders it as a
        message-tag attribute; an unnamed user message gains no `name` key."""
        self.template_manager.chat_template_name = None
        _use_chat_encoding(self.chat, "kimi_k3")
        self.tm.tokenizer.apply_chat_template.return_value = [7, 8, 9]
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "name": "tools_added", "content": "<tools_added>"},
                {"role": "user", "content": "Hello"},
            ],
        )

        self.chat._process_messages(request, is_multimodal=False)

        rendered_messages = self.tm.tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(rendered_messages[0]["name"], "tools_added")
        self.assertNotIn("name", rendered_messages[1])

    def test_kimi_k3_routes_video_through_one_structural_media_placeholder(self):
        self.template_manager.chat_template_name = None
        _use_chat_encoding(self.chat, "kimi_k3")
        self.tm.model_config.is_multimodal = True
        slots = {"<|media_pad|>": 99, "<|media_content|>": 98}
        self.tm.tokenizer.apply_chat_template.side_effect = (
            lambda messages, *, image_prompts, **_: [
                7,
                *(slots[s] for s in image_prompts),
                8,
            ]
        )
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": "https://example.com/video.mp4"},
                        },
                        {"type": "text", "text": "Describe it."},
                    ],
                }
            ],
        )

        original_messages = copy.deepcopy(request.messages)
        result = self.chat._process_messages(request, is_multimodal=True)
        self.assertEqual(request.messages, original_messages)

        call = self.tm.tokenizer.apply_chat_template.call_args
        self.assertEqual(call.kwargs["image_prompts"], ["<|media_pad|>"])
        self.assertEqual(
            call.args[0][0]["content"][0],
            {"type": "image_url", "image_url": {"url": ""}},
        )
        self.assertEqual(
            self.chat._engine_prompt(result, True), ("input_ids", [7, 99, 8])
        )
        self.assertIsNone(result.image_data)
        self.assertEqual(result.video_data, ["https://example.com/video.mp4"])
        self.assertEqual(result.modalities, ["video"])

    def test_kimi_k3_keeps_only_latest_two_videos_in_same_turn(self):
        self.template_manager.chat_template_name = None
        _use_chat_encoding(self.chat, "kimi_k3")
        self.tm.model_config.is_multimodal = True
        self.tm.tokenizer.apply_chat_template.return_value = [7, 99, 99, 8]
        videos = [
            "https://example.com/video-1.mp4",
            "https://example.com/video-2.mp4",
            "https://example.com/video-3.mp4",
        ]
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {
                    "role": "user",
                    "content": [
                        *[
                            {"type": "video_url", "video_url": {"url": url}}
                            for url in videos
                        ],
                        {"type": "text", "text": "Compare them."},
                    ],
                }
            ],
        )

        original_messages = copy.deepcopy(request.messages)
        result = self.chat._process_messages(request, is_multimodal=True)
        self.assertEqual(request.messages, original_messages)

        self.assertEqual(result.video_data, videos[-2:])
        self.assertEqual(result.modalities, ["video", "video"])
        self.assertIsNone(result.image_data)
        call = self.tm.tokenizer.apply_chat_template.call_args
        self.assertEqual(call.kwargs["image_prompts"], ["<|media_pad|>"] * 2)
        slot = {"type": "image_url", "image_url": {"url": ""}}
        self.assertEqual(
            call.args[0][0]["content"],
            [slot, slot, {"type": "text", "text": "Compare them."}],
        )
        self.assertEqual(len(request.messages[0].content), 4)

    def test_kimi_k3_keeps_only_latest_two_videos_across_turns(self):
        self.template_manager.chat_template_name = None
        _use_chat_encoding(self.chat, "kimi_k3")
        self.tm.model_config.is_multimodal = True
        self.tm.tokenizer.apply_chat_template.return_value = [7, 99, 99, 8]
        videos = [
            "https://example.com/video-1.mp4",
            "https://example.com/video-2.mp4",
            "https://example.com/video-3.mp4",
        ]
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": videos[0]}},
                        {"type": "text", "text": "First."},
                    ],
                },
                {"role": "assistant", "content": "First answer."},
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": videos[1]}},
                        {"type": "text", "text": "Second."},
                    ],
                },
                {"role": "assistant", "content": "Second answer."},
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": videos[2]}},
                        {"type": "text", "text": "Third."},
                    ],
                },
            ],
        )

        original_messages = copy.deepcopy(request.messages)
        result = self.chat._process_messages(request, is_multimodal=True)
        self.assertEqual(request.messages, original_messages)

        self.assertEqual(result.video_data, videos[-2:])
        self.assertEqual(result.modalities, ["video", "video"])
        self.assertIsNone(result.image_data)
        call = self.tm.tokenizer.apply_chat_template.call_args
        self.assertEqual(call.kwargs["image_prompts"], ["<|media_pad|>"] * 2)
        slot = {"type": "image_url", "image_url": {"url": ""}}
        self.assertEqual(
            [msg["content"] for msg in call.args[0] if msg["role"] == "user"],
            [
                [{"type": "text", "text": "First."}],
                [slot, {"type": "text", "text": "Second."}],
                [slot, {"type": "text", "text": "Third."}],
            ],
        )
        self.assertEqual(request.messages[0].content[0].video_url.url, videos[0])

    def test_kimi_k3_neutralizes_text_only_assistant_history(self):
        self.template_manager.chat_template_name = None
        _use_chat_encoding(self.chat, "kimi_k3")
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": "Run it"},
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "Read <|kimi_image_placeholder|>",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": "not-json <|kimi_image_placeholder|>",
                            },
                        }
                    ],
                },
            ],
        )

        self.chat._process_messages(request, is_multimodal=False)

        messages = self.tm.tokenizer.apply_chat_template.call_args.args[0]
        kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
        self.assertEqual(messages[-1]["role"], "assistant")
        self.assertEqual(
            messages[-1]["reasoning_content"],
            "Read <| kimi_image_placeholder |>",
        )
        self.assertEqual(
            messages[-1]["tool_calls"][0]["function"]["arguments"],
            "not-json <| kimi_image_placeholder |>",
        )
        self.assertNotIn("image_prompts", kwargs)

    def test_kimi_k3_keeps_tool_call_arguments_bytes(self):
        """The K3 encoder keeps a nested argument value's original JSON text;
        parsing the arguments to a dict first would re-serialize it."""
        self.template_manager.chat_template_name = None
        _use_chat_encoding(self.chat, "kimi_k3")
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        arguments = '{"options": { "unit" : "c" , "days" : 3 }}'
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": "Weather?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "weather", "arguments": arguments},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call-1", "content": "Sunny"},
            ],
        )

        self.chat._process_messages(request, is_multimodal=False)

        messages = self.tm.tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(
            messages[1]["tool_calls"][0]["function"]["arguments"], arguments
        )

    def test_kimi_k3_explicit_tool_choice_none_reaches_encoder_without_tools(self):
        """An explicit tool_choice=none is rendered even without tools; the
        default "none" of a request without tools is not."""
        self.template_manager.chat_template_name = None
        _use_chat_encoding(self.chat, "kimi_k3")
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        messages = [{"role": "user", "content": "Hi"}]
        for kwargs, expected in (({"tool_choice": "none"}, "none"), ({}, None)):
            with self.subTest(kwargs=kwargs):
                request = ChatCompletionRequest(model="x", messages=messages, **kwargs)
                self.assertEqual(request.tool_choice, "none")

                self.chat._process_messages(request, is_multimodal=False)

                call_kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
                self.assertEqual(call_kwargs.get("tool_choice"), expected)

    def test_validate_request_accepts_draft07_schema_identifiers(self):
        """A plain-name ``$id`` fragment is valid draft-07 but fails the 2020-12
        metaschema; it constrains nothing, so the tool is accepted."""
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {
                            "$id": "#lookup",
                            "type": "object",
                            "properties": {"q": {"type": "string"}},
                        },
                    },
                }
            ],
        )

        self.assertIsNone(self.chat._validate_request(request))

    def test_message_tools_participate_in_validation_across_encodings(self):
        tool = {
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {"type": "object"},
            },
        }
        messages = [
            {"role": "system", "content": "", "tools": [tool]},
            {"role": "user", "content": "Weather?"},
        ]
        for chat_encoding_spec in (None, "dsv4", "dsv32", "kimi_k3"):
            with self.subTest(chat_encoding_spec=chat_encoding_spec):
                self.chat.chat_encoding_spec = chat_encoding_spec
                automatic = ChatCompletionRequest(
                    model="x", messages=messages, tool_choice=None
                )
                self.assertEqual(automatic.tool_choice, "auto")
                self.assertIsNone(self.chat._validate_request(automatic))

                required = ChatCompletionRequest(
                    model="x", messages=messages, tool_choice="required"
                )
                self.assertIsNone(self.chat._validate_request(required))

                duplicate = ChatCompletionRequest(
                    model="x",
                    messages=messages,
                    tools=[tool],
                    tool_choice="required",
                )
                self.assertEqual(
                    self.chat._validate_request(duplicate),
                    "Tool names must be unique across request and message tools.",
                )

    def test_history_tool_call_arguments_must_be_a_json_object(self):
        """History tool call arguments must parse to a JSON object, for Jinja
        templates and the DeepSeek encoders alike; an object-shaped OpenAI JSON
        string reaches a Jinja template as a dict."""
        self.template_manager.chat_template_name = None
        self.template_manager.jinja_template_content_format = "string"

        def request(arguments):
            call = {"name": "get_weather", "arguments": arguments}
            return ChatCompletionRequest(
                model="x",
                messages=[
                    {"role": "user", "content": "Where is it raining?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": call}
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                ],
            )

        for spec in (None, "dsv32"):
            self.chat.chat_encoding_spec = spec
            for arguments in ('"Beijing"', '["Beijing"]'):
                with self.subTest(spec=spec, arguments=arguments):
                    self.tm.tokenizer.apply_chat_template.reset_mock()
                    with self.assertRaisesRegex(ValueError, "must be a JSON object"):
                        self.chat._process_messages(
                            request(arguments), is_multimodal=False
                        )
                    self.tm.tokenizer.apply_chat_template.assert_not_called()
            with self.subTest(spec=spec, arguments="object"):
                self.chat._process_messages(
                    request('{"city": "Beijing"}'), is_multimodal=False
                )
                if spec is None:
                    messages = self.tm.tokenizer.apply_chat_template.call_args.args[0]
                    self.assertEqual(
                        messages[1]["tool_calls"][0]["function"]["arguments"],
                        {"city": "Beijing"},
                    )

    def test_kimi_k3_rejects_message_tools_the_encoding_cannot_render(self):
        def tool(name="lookup", **fields):
            return {"type": "function", "function": {"name": name}, **fields}

        def declare(role, tools, content=""):
            return [
                {"role": role, "content": content, "tools": tools},
                {"role": "user", "content": "Hi?"},
            ]

        untyped = {"function": {"name": "lookup"}}
        invalid = {
            "user message": (declare("user", [tool()], "Hi"), "not 'user'"),
            "assistant message": (declare("assistant", [tool()]), "not 'assistant'"),
            "system message with content": (
                declare("system", [tool()], "A"),
                "must not also carry content",
            ),
            "missing type": (declare("system", [untyped]), "missing"),
            "non-function type": (
                declare("system", [tool(type="bogus")]),
                "got 'bogus'",
            ),
            "name starts with a digit": (
                declare("system", [tool("1x")]),
                "must start with",
            ),
            "name with a symbol": (declare("system", [tool("a@b")]), "must start with"),
            "empty name": (
                declare("system", [tool("")]),
                "'function.name' is required",
            ),
            "name over 256 chars": (
                declare("system", [tool("a" * 257)]),
                "at most 256 characters",
            ),
        }
        # The request validator sees the original role and tools before the
        # message union can discard a misplaced tools field.
        for name, (messages, detail) in invalid.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError) as error:
                    ChatCompletionRequest(model="x", messages=messages)
                self.assertIn("messages[0]", str(error.exception))
                self.assertIn(detail, str(error.exception))

        cases = {
            "root message": (declare("root", [tool()], "You are A."), True),
            "system message": (declare("system", [tool("_a-1" + "b" * 252)]), False),
            "developer message": (declare("developer", [tool()], None), False),
        }
        for chat_encoding_spec in (None, "kimi_k3"):
            _use_chat_encoding(self.chat, chat_encoding_spec)
            for name, (messages, rejected_by_k3) in cases.items():
                with self.subTest(chat_encoding_spec=chat_encoding_spec, case=name):
                    error = self.chat._validate_request(
                        ChatCompletionRequest(model="x", messages=messages)
                    )
                    self.assertEqual(
                        error is not None,
                        rejected_by_k3 and chat_encoding_spec == "kimi_k3",
                        error,
                    )

    def test_kimi_k3_forced_tool_call_overrides_json_response_format(self):
        self.template_manager.chat_template_name = None
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        tool = {"type": "function", "function": {"name": "get_weather"}}
        json_object = {"type": "json_object"}
        json_schema = {
            "type": "json_schema",
            "json_schema": {"name": "a", "schema": {"type": "object"}},
        }
        named = {"type": "function", "function": {"name": "get_weather"}}
        cases = (
            ("kimi_k3", "required", json_object, None, True),
            ("kimi_k3", named, json_schema, None, True),
            ("kimi_k3", "required", json_object, "a+", False),
            (None, "required", json_object, None, False),
        )
        for spec, tool_choice, response_format, regex, accepted in cases:
            _use_chat_encoding(self.chat, spec)
            self.chat.tool_call_parser = "kimi_k3" if spec else "hermes"
            request = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Weather in Paris?"}],
                tools=[tool],
                tool_choice=tool_choice,
                response_format=response_format,
                regex=regex,
            )
            with self.subTest(spec=spec, tool_choice=tool_choice, regex=regex):
                if not accepted:
                    with self.assertRaisesRegex(ValueError, "cannot be combined"):
                        self.chat._convert_to_internal_request(
                            request, self.fastapi_request
                        )
                    continue
                adapted, _ = self.chat._convert_to_internal_request(
                    request, self.fastapi_request
                )
                self.assertNotIn("json_schema", adapted.sampling_params)
                self.assertIn("structural_tag", adapted.sampling_params)
                kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
                self.assertEqual(
                    kwargs["response_format"]["type"], response_format["type"]
                )

    def test_kimi_k3_json_response_format_constraints(self):
        """json_object stays prompt-guided; a strict json_schema is constrained
        inside the K3 response block, so its markers stay admissible, and stops
        on the message close a model trapped in a JSON string would write. Only
        the unconstrained output stops on a think close written without thinking;
        in a JSON string it is data."""
        self.template_manager.chat_template_name = None
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        _use_chat_encoding(self.chat, "kimi_k3")
        self.chat.tool_call_parser = "kimi_k3"
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
        cases = (
            ({"type": "json_object"}, None),
            (
                {"type": "json_schema", "json_schema": {"name": "a", "schema": schema}},
                get_kimik3_json_response_structural_tag(schema).model_dump(
                    by_alias=True
                ),
            ),
        )
        for response_format, expected_tag in cases:
            with self.subTest(response_format=response_format["type"]):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "Return JSON"}],
                    response_format=response_format,
                    stop=["END"],
                    thinking={"type": "disabled"},
                )
                if response_format["type"] == "json_schema":
                    request._kimi_k3_canonical_response_schema = schema
                adapted, _ = self.chat._convert_to_internal_request(
                    request, self.fastapi_request
                )
                params = adapted.sampling_params
                self.assertIsNone(params.get("json_schema"))
                tag = params.get("structural_tag")
                self.assertEqual(
                    json.loads(tag) if tag is not None else None, expected_tag
                )
                self.assertIn("END", params["stop"])
                self.assertEqual(
                    MESSAGE_CLOSE in params["stop"], expected_tag is not None
                )
                self.assertEqual(THINK_CLOSE in params["stop"], expected_tag is None)
                kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
                self.assertEqual(
                    kwargs["response_format"]["type"], response_format["type"]
                )

    def test_kimi_k3_prefilled_json_keeps_marker_literals(self):
        self.template_manager.chat_template_name = None
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        _use_chat_encoding(self.chat, "kimi_k3")
        self.chat.tool_call_parser = "kimi_k3"
        self.chat.reasoning_parser = "kimi_k3"
        schema = {"type": "string"}
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Return JSON"}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "s", "schema": schema, "strict": True},
            },
            thinking={"type": "disabled"},
            stop=["END"],
        )
        request._kimi_k3_canonical_response_schema = schema
        ids = {
            THINK_OPEN: [900, 910, 902],
            THINK_CLOSE: [901, 910, 902],
            TOOLS_OPEN: [900, 911, 902],
            MESSAGE_CLOSE: [901, 912, 902],
        }
        with patch.object(self.chat, "_kimi_k3_marker_stop_ids", side_effect=ids.get):
            adapted, _ = self.chat._convert_to_internal_request(
                request, self.fastapi_request
            )
        custom = adapted.sampling_params["custom_params"]
        self.assertIsNone(get_request_conditional_token_ban(custom))
        self.assertEqual(
            list(get_request_stop_token_sequences(custom)), [tuple(ids[MESSAGE_CLOSE])]
        )
        self.assertFalse(adapted.require_reasoning)
        self.assertIn("END", adapted.sampling_params["stop"])
        answer = json.dumps("literal " + THINK_CLOSE + RESPONSE_CLOSE + TOOLS_OPEN)
        output = answer + RESPONSE_CLOSE + MESSAGE_CLOSE
        parser = ReasoningParser("kimi_k3", request=request, force_reasoning=False)
        self.assertEqual(parser.parse_non_stream(output), ("", answer))
        parser = ReasoningParser("kimi_k3", request=request, force_reasoning=False)
        pieces = [parser.parse_stream_chunk(c) for c in output]
        pieces.append(parser.parse_stream_end())
        self.assertEqual("".join(s for _, s in pieces), answer)
        self.assertFalse(any(r for r, _ in pieces))
        self.assertNotIn(TOOLS_OPEN, adapted.sampling_params["stop"])

    def test_kimi_k3_stops_reasoning_written_without_thinking(self):
        """Only a prompt that opens the response channel stops on a think close,
        and only a request without a tool-call parser stops on a tools open; both
        stop on the special-token ids, and the client's own stops are kept. With
        a tool-call parser, the client's stops end at the tools open instead and
        the server's tools close stop does not."""
        self.template_manager.chat_template_name = None
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        special = {"<|open|>": 900, "<|close|>": 901, "<|sep|>": 902}
        names = {"think": 910, "tools": 911, "message": 912, "response": 913}

        def encode(text, **kwargs):
            match = re.fullmatch(r"(<\|\w+\|>)(\w+)(<\|sep\|>)", text)
            if match is None:
                return [special.get(text, names.get(text, 999))]
            head, name, tail = match.groups()
            return [special[head], names[name], special[tail]]

        self.tm.tokenizer.encode.side_effect = encode
        self.tm.tokenizer.convert_tokens_to_ids.side_effect = special.get
        _use_chat_encoding(self.chat, "kimi_k3")
        self.chat.tool_call_parser = "kimi_k3"
        tool = {"type": "function", "function": {"name": "lookup"}}
        think_close, tools_open = (901, 910, 902), (900, 911, 902)
        cases = (
            ({}, None, False, True),
            ({"reasoning_effort": "none"}, None, True, True),
            ({"thinking": {"type": "disabled"}}, None, True, True),
            ({"chat_template_kwargs": {"thinking": False}}, None, True, True),
            ({"thinking": {"type": "disabled"}, "tools": [tool]}, None, True, False),
            ({"tools": [tool]}, None, False, False),
            ({}, {"content": "1, 2,"}, True, True),
            ({"input_ids": [11, 12]}, {"content": "1, 2,"}, True, True),
            ({}, {"name": "Alice"}, True, True),
            ({}, {"reasoning_content": "Count up."}, False, True),
        )
        for fields, partial, stops_think, stops_tools in cases:
            with self.subTest(fields=fields, partial=partial):
                messages = [{"role": "user", "content": "Hi"}]
                if partial is not None:
                    messages.append({"role": "assistant", "partial": True, **partial})
                request = ChatCompletionRequest(
                    model="x", messages=messages, stop=["END"], **fields
                )
                adapted, _ = self.chat._convert_to_internal_request(
                    request, self.fastapi_request
                )
                params = adapted.sampling_params
                self.assertIn("END", params["stop"])
                self.assertNotIn(THINK_CLOSE, params["stop"])
                self.assertNotIn(TOOLS_OPEN, params["stop"])
                sequences = get_request_stop_token_sequences(params["custom_params"])
                self.assertEqual(think_close in sequences, stops_think)
                self.assertEqual(
                    get_request_conditional_token_ban(params["custom_params"]),
                    (910, (900, 901)) if stops_think else None,
                )
                self.assertEqual(tools_open in sequences, stops_tools)
                self.assertEqual(
                    get_request_tool_calls_start(params["custom_params"]),
                    None if stops_tools else (list(tools_open), [TOOLS_CLOSE]),
                )
                if partial is None:
                    kwargs = self.tm.tokenizer.apply_chat_template.call_args.kwargs
                    self.assertEqual(stops_think, not kwargs.get("thinking", True))

    def test_slow_tool_schema_validation_is_reported(self):
        def tool(name):
            return {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {
                        "type": "object",
                        "properties": {uuid.uuid4().hex: {"type": "string"}},
                    },
                },
            }

        messages = [
            {"role": "system", "content": "", "tools": [tool("from_message")]},
            {"role": "user", "content": "hi"},
        ]
        tools = [tool("from_request")]
        # Every clock read advances 0.5 s, so the validation looks slow.
        clock = patch(
            "sglang.srt.entrypoints.openai.serving_chat.monotonic_time",
            side_effect=itertools.count(step=0.5),
        )
        with (
            clock,
            envs.SGLANG_LOG_SLOW_PREPROCESSING_MS.override(100),
            patch(
                "sglang.srt.entrypoints.openai.serving_chat.check_tool_parameters_schema",
                return_value=False,
            ),
        ):
            for expected_fallbacks in (0, 0):  # valid schemas use the Rust check
                request = ChatCompletionRequest(
                    model="x", messages=messages, tools=tools, rid="rid-7"
                )
                with self.assertLogs(
                    "sglang.srt.entrypoints.openai.serving_base", level="WARNING"
                ) as logs:
                    self.assertIsNone(self.chat._validate_request(request))
                self.assertEqual(len(logs.output), 1)
                self.assertIn(
                    "tool schema validation on the event loop", logs.output[0]
                )
                self.assertIn(
                    f"rid=rid-7, tools=2, python_fallbacks={expected_fallbacks}",
                    logs.output[0],
                )

    def test_tool_schema_validation_counts_failed_full_checks(self):
        def tools(*parameters):
            return [
                Tool.model_validate(
                    {"type": "function", "function": {"name": f"t{i}", "parameters": p}}
                )
                for i, p in enumerate(parameters)
            ]

        valid = {"type": "object", "properties": {uuid.uuid4().hex: {}}}
        invalid = {"type": "object", "required": uuid.uuid4().hex}  # not an array
        cyclic = {"type": "object", "properties": {}}
        cyclic["properties"]["self"] = cyclic
        valid_fallbacks = int(check_tool_parameters_schema(valid))

        error, checked = self.chat._validate_tool_schemas(tools(invalid))
        self.assertIn("Tool 0 function has invalid 'parameters' schema", error)
        self.assertEqual(checked, 1)
        self.assertEqual(
            self.chat._validate_tool_schemas(tools(valid)), (None, valid_fallbacks)
        )
        # A successful check followed by a failed check.
        error, checked = self.chat._validate_tool_schemas(tools(valid, invalid))
        self.assertIn("Tool 1 function has invalid 'parameters' schema", error)
        self.assertEqual(checked, valid_fallbacks + 1)
        # The cycle stops normalization before any check runs.
        error, checked = self.chat._validate_tool_schemas(tools(cyclic))
        self.assertIn("too deeply nested or contains a cycle", error)
        self.assertEqual(checked, 0)

    def test_tool_schema_validation_counts_only_python_fallbacks(self):
        def tool(name, parameters):
            payload = {
                "type": "function",
                "function": {"name": name},
            }
            if parameters is not None:
                payload["function"]["parameters"] = parameters
            return Tool.model_validate(payload)

        schemas = [
            tool("rust", {"type": "object"}),
            tool("python", {"type": "object"}),
            tool("none", None),
        ]
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.check_tool_parameters_schema",
            side_effect=[False, True],
        ) as check_schema:
            error, python_fallbacks = self.chat._validate_tool_schemas(schemas)

        self.assertIsNone(error)
        self.assertEqual(python_fallbacks, 1)
        self.assertEqual(check_schema.call_count, 2)

    def test_stop_str_isolation_between_requests(self):
        """Test that stop strings from one request don't affect subsequent requests.

        This tests the fix for the bug where conv.stop_str was being mutated globally,
        causing stop strings from one request to persist in subsequent requests.
        """
        # Mock conversation template with initial stop_str
        initial_stop_str = ["\n"]

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            # Create a mock conversation object that will be returned by generate_chat_conv
            conv_ins = Mock()
            conv_ins.get_prompt.return_value = "Test prompt"
            conv_ins.image_data = None
            conv_ins.audio_data = None
            conv_ins.modalities = []
            conv_ins.stop_str = (
                initial_stop_str.copy()
            )  # Template's default stop strings
            conv_mock.return_value = conv_ins

            # First request with additional stop string
            req1 = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "First request"}],
                stop=["CUSTOM_STOP"],
            )

            # Call the actual _apply_conversation_template method (not mocked)
            result1 = self.chat._apply_conversation_template(req1, is_multimodal=False)

            # Verify first request has both stop strings
            expected_stop1 = initial_stop_str + ["CUSTOM_STOP"]
            self.assertEqual(result1.stop, expected_stop1)

            # Verify the original template's stop_str wasn't mutated after first request
            self.assertEqual(conv_ins.stop_str, initial_stop_str)

            # Second request without additional stop string
            req2 = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "Second request"}],
                # No custom stop strings
            )
            result2 = self.chat._apply_conversation_template(req2, is_multimodal=False)

            # Verify second request only has original stop strings (no CUSTOM_STOP from req1)
            self.assertEqual(result2.stop, initial_stop_str)
            self.assertNotIn("CUSTOM_STOP", result2.stop)
            self.assertEqual(conv_ins.stop_str, initial_stop_str)

    def test_unstreamed_tool_args_completion(self):
        """Test that remaining tool call arguments are sent when generation finishes."""

        # Mock FunctionCallParser with detector that has partial tool call data
        mock_parser = Mock()
        mock_detector = Mock(incomplete_tool_call_indices=set())

        # Simulate a tool call that was partially streamed
        mock_detector.prev_tool_call_arr = [
            {
                "name": "get_weather",
                "arguments": {"location": "San Francisco", "unit": "celsius"},
            }
        ]
        mock_detector.streamed_args_for_tool = [
            '{"location": "San Francisco"'  # Partial arguments streamed so far
        ]
        mock_parser.detector = mock_detector

        content = {
            "meta_info": {
                "id": "chatcmpl-test123",
            }
        }

        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "What's the weather?"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )

        # Test the completion method
        result = self.chat._check_for_unstreamed_tool_args(
            parser=mock_parser,
            content=content,
            request=request,
            index=0,
            created=123,
        )

        # Should return a chunk with remaining arguments
        self.assertIsNotNone(result, "Should return chunk with remaining arguments")

        # Parse the result to verify content
        self.assertTrue(result.startswith("data: "))
        chunk = json.loads(result[6:])
        self.assertEqual(chunk["created"], 123)
        tool_calls = chunk["choices"][0]["delta"]["tool_calls"]
        self.assertEqual(len(tool_calls), 1)
        arguments = tool_calls[0]["function"]["arguments"]
        self.assertIn(', "unit": "celsius"}', arguments)

        self.assertIn(
            '"finish_reason":null',
            result,
            "Should not include finish_reason in completion chunk",
        )

    def test_unstreamed_tool_args_no_completion_needed(self):
        """Test that no completion chunk is sent when all arguments were already streamed."""

        # Mock FunctionCallParser with detector that has complete tool call data
        mock_parser = Mock()
        mock_detector = Mock(incomplete_tool_call_indices=set())

        # Simulate a tool call that was completely streamed
        mock_detector.prev_tool_call_arr = [
            {"name": "get_weather", "arguments": {"location": "San Francisco"}}
        ]
        mock_detector.streamed_args_for_tool = [
            '{"location": "San Francisco"}'  # All arguments already streamed
        ]
        mock_parser.detector = mock_detector

        content = {
            "meta_info": {
                "id": "chatcmpl-test123",
            }
        }

        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "What's the weather?"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )

        # Test the completion method
        result = self.chat._check_for_unstreamed_tool_args(
            parser=mock_parser,
            content=content,
            request=request,
            index=0,
            created=123,
        )

        # Should return None since no completion is needed
        self.assertIsNone(result, "Should return None when no completion is needed")

    def test_unstreamed_tool_args_raw_string_no_completion_needed(self):
        """Test raw JSON string arguments are not JSON-encoded again at finish."""

        mock_parser = Mock()
        mock_detector = Mock(incomplete_tool_call_indices=set())
        mock_detector.prev_tool_call_arr = [
            {"name": "report_template_recognition_commit", "arguments": "{}"}
        ]
        mock_detector.streamed_args_for_tool = ["{}"]
        mock_parser.detector = mock_detector

        content = {
            "meta_info": {
                "id": "chatcmpl-test123",
            }
        }

        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "commit"}],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "report_template_recognition_commit"},
                }
            ],
        )

        result = self.chat._check_for_unstreamed_tool_args(
            parser=mock_parser,
            content=content,
            request=request,
            index=0,
            created=123,
        )

        self.assertIsNone(result, "Should not append encoded quotes")

    def test_unstreamed_tool_args_skip_a_call_that_never_closed(self):
        mock_parser = Mock()
        mock_parser.detector = Mock(
            incomplete_tool_call_indices={0},
            prev_tool_call_arr=[
                {
                    "name": "get_weather",
                    "arguments": {"location": "San Francisco", "unit": "celsius"},
                }
            ],
            streamed_args_for_tool=['{"location": "San Francisco"'],
        )
        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "What's the weather?"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )

        result = self.chat._check_for_unstreamed_tool_args(
            parser=mock_parser,
            content={"meta_info": {"id": "chatcmpl-test123"}},
            request=request,
            index=0,
            created=123,
        )

        self.assertIsNone(result)

    def test_unstreamed_tool_args_raw_string_completion(self):
        """Test remaining raw JSON string arguments are sent at finish."""

        mock_parser = Mock()
        mock_detector = Mock(incomplete_tool_call_indices=set())
        mock_detector.prev_tool_call_arr = [
            {
                "name": "get_weather",
                "arguments": '{"location": "San Francisco", "unit": "celsius"}',
            }
        ]
        mock_detector.streamed_args_for_tool = ['{"location": "San Francisco"']
        mock_parser.detector = mock_detector

        content = {
            "meta_info": {
                "id": "chatcmpl-test123",
            }
        }

        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "What's the weather?"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )

        result = self.chat._check_for_unstreamed_tool_args(
            parser=mock_parser,
            content=content,
            request=request,
            index=0,
            created=123,
        )

        self.assertIsNotNone(result, "Should return chunk with remaining arguments")
        chunk = json.loads(result[6:])
        tool_calls = chunk["choices"][0]["delta"]["tool_calls"]
        self.assertEqual(tool_calls[0]["function"]["arguments"], ', "unit": "celsius"}')

    def test_unstreamed_tool_args_no_parser_data(self):
        """Test that no completion chunk is sent when parser has no tool call data."""

        # Mock FunctionCallParser with empty detector
        mock_parser = Mock()
        mock_detector = Mock(incomplete_tool_call_indices=set())
        mock_detector.prev_tool_call_arr = []
        mock_detector.streamed_args_for_tool = []
        mock_parser.detector = mock_detector

        content = {
            "meta_info": {
                "id": "chatcmpl-test123",
            }
        }

        request = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "What's the weather?"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )

        # Test the completion method
        result = self.chat._check_for_unstreamed_tool_args(
            parser=mock_parser,
            content=content,
            request=request,
            index=0,
            created=123,
        )

        # Should return None since there's no parser data
        self.assertIsNone(
            result, "Should return None when parser has no tool call data"
        )

    # ------------- kimi_k2 tool_call_id formatting -------------
    def test_kimi_k2_non_streaming_tool_call_id_with_history(self):
        """Ensure non-streaming tool_call.id increase with tool calls history for kimi_k2 parser."""

        # Force kimi_k2 parser
        self.chat.tool_call_parser = "kimi_k2"

        # Prepare request with tool calls history
        req = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": "What's the weather today in paris?"},
                {
                    "role": "assistant",
                    "content": "Let me do some search first.",
                    "tool_calls": [
                        {
                            "id": "functions.get_weather:0",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Paris"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "content": "It's rainy in paris now.",
                    "tool_call_id": "functions.get_weather:0",
                },
                {
                    "role": "assistant",
                    "content": "It's rainy now.",
                },
                {
                    "role": "user",
                    "content": "What about LA and Tokyo?",
                },
            ],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            stream=False,
        )

        # Mock FunctionCallParser.parse_non_stream to return one tool call
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
        ) as ParserMock:
            parser_instance = ParserMock.return_value

            # Build a mock ToolCallItem-like object
            call_info = Mock()
            call_info.name = "get_weather"
            call_info.parameters = '{"city":"Loa Angeles"}'
            # Kimi-K2 series models might generate fixed number tool_indx,
            # ignoring the tool calls history and mess up all the following tool calls
            call_info.tool_index = 0

            call_info2 = Mock()
            call_info2.name = "get_weather"
            call_info2.parameters = '{"city":"Tokyo"}'
            call_info2.tool_index = 1

            parser_instance.has_tool_call.return_value = True
            parser_instance.parse_non_stream.return_value = (
                "",
                [call_info, call_info2],
            )

            finish_reason = {"type": "stop", "matched": None}
            tools = [
                {"type": "function", "function": {"name": "get_weather"}},
            ]

            history_tool_calls_cnt = self.chat._get_history_tool_calls_cnt(req)
            tool_calls, remaining_text, _ = self.chat._process_tool_calls(
                text="<|tool_calls_section_begin|>...",
                tools=tools,
                finish_reason=finish_reason,
                history_tool_calls_cnt=history_tool_calls_cnt,
            )

            self.assertEqual(history_tool_calls_cnt, 1)
            self.assertIsNotNone(tool_calls)
            self.assertEqual(len(tool_calls), 2)
            self.assertEqual(tool_calls[0].id, "functions.get_weather:1")
            self.assertEqual(tool_calls[0].function.name, "get_weather")
            self.assertEqual(tool_calls[1].id, "functions.get_weather:2")
            self.assertEqual(tool_calls[1].function.name, "get_weather")

    def test_generic_tool_call_id_unique_when_history_count_repeats(self):
        self.chat.tool_call_parser = "deepseekv4"
        call_item = Mock()
        call_item.name = "Bash"
        call_item.tool_index = 0

        first = self.chat._process_tool_call_id(call_item, history_tool_calls_cnt=3)
        second = self.chat._process_tool_call_id(call_item, history_tool_calls_cnt=3)

        self.assertNotEqual(first, second)
        self.assertRegex(first, r"^call_[0-9a-f]{24}$")
        self.assertRegex(second, r"^call_[0-9a-f]{24}$")

    def test_non_streaming_tool_call_index_is_the_call_ordinal(self):
        """Two calls to one tool are numbered 0 and 1, as in the streaming deltas,
        not by the detector's tool_index (0 for both)."""
        self.chat.tool_call_parser = "deepseekv4"
        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
        ) as ParserMock:
            parser_instance = ParserMock.return_value
            calls = []
            for city in ("San Francisco", "London"):
                call_info = Mock()
                call_info.name = "get_weather"
                call_info.parameters = json.dumps({"location": city})
                call_info.tool_index = 0
                calls.append(call_info)
            parser_instance.has_tool_call.return_value = True
            parser_instance.parse_non_stream.return_value = ("", calls)

            tool_calls, _, finish_reason = self.chat._process_tool_calls(
                text="<｜DSML｜tool_calls>...",
                tools=tools,
                finish_reason={"type": "stop", "matched": None},
                history_tool_calls_cnt=0,
            )

        self.assertEqual([tc.index for tc in tool_calls], [0, 1])
        self.assertEqual(
            [tc.function.arguments for tc in tool_calls],
            [
                json.dumps({"location": "San Francisco"}),
                json.dumps({"location": "London"}),
            ],
        )
        self.assertEqual(finish_reason["type"], "tool_calls")

    def test_iquest_release_tool_modes_through_streaming_serving(self):
        self.chat.tool_call_parser = "iquest_q1"
        self.chat.reasoning_parser = "iquest_q1"
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "run",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"],
                    },
                },
            }
        ]
        named = ToolChoice(function=ToolChoiceFuncName(name="run"))
        payloads = (
            (
                "auto",
                "before<iquest_tool_call>run<arg_key>code</arg_key>"
                "<arg_value>你好</arg_value></iquest_tool_call>after",
                "beforeafter",
            ),
            ("required", '[{"name":"run","parameters":{"code":"你好"}}]', ""),
            (named, '{ "code": "你好" }', ""),
        )
        for choice, payload, expected_content in payloads:
            for thinking in (True, False):
                wire = ("work</think>" if thinking else "") + payload
                for finish in ("stop", "length"):
                    for size in (1,):
                        with self.subTest(
                            choice=choice, thinking=thinking, finish=finish, size=size
                        ):
                            req = ChatCompletionRequest(
                                model="x",
                                messages=[{"role": "user", "content": "run"}],
                                input_ids=[1],
                                tools=tools,
                                tool_choice=choice,
                                chat_template_kwargs={"thinking": thinking},
                                stream=True,
                            )
                            processed = self.chat._process_messages(req, False)
                            self.assertFalse(req.skip_special_tokens)
                            constraint = processed.tool_call_constraint
                            if choice == "auto":
                                self.assertIsNone(constraint)
                            else:
                                self.assertEqual(constraint[0], "json_schema")
                                self.assertEqual(
                                    constraint[1]["type"],
                                    "object" if choice == named else "array",
                                )

                            async def generate():
                                for end in range(size, len(wire) + size, size):
                                    yield {
                                        "text": wire[:end],
                                        "meta_info": {
                                            "id": "chatcmpl-iquest-release",
                                            "prompt_tokens": 1,
                                            "completion_tokens": min(end, len(wire)),
                                            "finish_reason": (
                                                {"type": finish, "matched": None}
                                                if end >= len(wire)
                                                else None
                                            ),
                                        },
                                        "index": 0,
                                    }

                            self.tm.generate_request.return_value = generate()
                            chunks = self._parse_chunks(
                                self._run_chat_stream(None, req)
                            )
                            self.assertFalse(any("error" in chunk for chunk in chunks))
                            choices = [
                                c for chunk in chunks for c in chunk.get("choices", [])
                            ]
                            deltas = [c.get("delta", {}) for c in choices]
                            self.assertEqual(
                                "".join(d.get("content") or "" for d in deltas),
                                expected_content,
                            )
                            self.assertEqual(
                                "".join(
                                    d.get("reasoning_content") or "" for d in deltas
                                ),
                                "work" if thinking else "",
                            )
                            calls = [
                                c for d in deltas for c in (d.get("tool_calls") or [])
                            ]
                            self.assertEqual(
                                [
                                    c["function"]["name"]
                                    for c in calls
                                    if c["function"].get("name")
                                ],
                                ["run"],
                            )
                            self.assertTrue(all(c["index"] == 0 for c in calls))
                            self.assertEqual(
                                json.loads(
                                    "".join(
                                        c["function"].get("arguments") or ""
                                        for c in calls
                                    )
                                ),
                                {"code": "你好"},
                            )
                            self.assertEqual(
                                [
                                    c["finish_reason"]
                                    for c in choices
                                    if c.get("finish_reason")
                                ],
                                ["tool_calls" if finish == "stop" else finish],
                            )

    def test_iquest_named_tool_rejects_invalid_arguments(self):
        self.chat.tool_call_parser = "iquest_q1"
        choice = ToolChoice(function=ToolChoiceFuncName(name="run"))
        for payload, finish in (
            ('{"code":', {"type": "length", "length": 16}),
            ("42", {"type": "stop", "matched": "stop-marker"}),
        ):
            with self.subTest(payload=payload):
                calls, text, finish_reason = self.chat._process_tool_calls(
                    text=payload,
                    tools=ChatCompletionRequest(
                        model="test",
                        messages=[],
                        tools=[{"type": "function", "function": {"name": "run"}}],
                    ).tools,
                    finish_reason=dict(finish),
                    tool_choice=choice,
                )
                self.assertIsNone(calls)
                self.assertEqual(text, payload)
                self.assertEqual(finish_reason, finish)

    def test_required_tool_choice_skips_json_fallback_for_native_parser(self):
        """A structural-tag parser owns the output format, so a missing tool
        call must not be pushed through the json_schema array fallback."""
        self.chat.tool_call_parser = "kimi_k3"
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ]
        texts = {
            "prose": "<|open|>response<|sep|>I'll check that.<|close|>response<|sep|>",
            "empty": "",
            "json_object": '{"name": "get_weather", "parameters": {"city": "Paris"}}',
        }
        for choice in (
            "required",
            ToolChoice(function=ToolChoiceFuncName(name="get_weather")),
        ):
            for label, text in texts.items():
                with self.subTest(tool_choice=choice, payload=label):
                    finish_reason = {"type": "stop", "matched": None}
                    with self.assertLogs(
                        "sglang.srt.entrypoints.openai.serving_chat", level="WARNING"
                    ) as logs:
                        tool_calls, remaining, finish_reason = (
                            self.chat._process_tool_calls(
                                text=text,
                                tools=tools,
                                finish_reason=finish_reason,
                                tool_choice=choice,
                            )
                        )
                    self.assertIsNone(tool_calls)
                    self.assertEqual(remaining, text)
                    self.assertEqual(finish_reason["type"], "stop")
                    self.assertNotIn("Tool call parsing error", "\n".join(logs.output))

    def test_truncated_native_tool_call_logs_and_drops(self):
        """A tools section cut off before its closing tag parses to zero calls
        without raising; the sync path used to drop it with no log at all."""
        self.chat.tool_call_parser = "kimi_k3"
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ]
        truncated = TOOLS_OPEN + '<|open|>call tool="get_weather" index="1"<|sep|>'
        for choice in ("auto", "required"):
            with self.subTest(tool_choice=choice):
                finish_reason = {"type": "stop", "matched": None}
                with self.assertLogs(
                    "sglang.srt.entrypoints.openai.serving_chat", level="WARNING"
                ) as logs:
                    tool_calls, remaining, finish_reason = (
                        self.chat._process_tool_calls(
                            text=truncated,
                            tools=tools,
                            finish_reason=finish_reason,
                            tool_choice=choice,
                        )
                    )
                self.assertIsNone(tool_calls)
                self.assertEqual(remaining, "")
                self.assertEqual(finish_reason["type"], "stop")
                self.assertIn("no complete call", "\n".join(logs.output))

    def test_required_tool_choice_json_fallback_tolerates_odd_shapes(self):
        """Parsers without a structural tag keep the JSON array fallback, but a
        non-array payload degrades instead of raising an opaque TypeError."""
        self.chat.tool_call_parser = "glm"
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ]
        cases = [
            (
                '[{"name": "get_weather", "parameters": {"city": "Paris"}}]',
                '{"city": "Paris"}',
            ),
            (
                '{"name": "get_weather", "parameters": {"city": "Paris"}}',
                '{"city": "Paris"}',
            ),
            ('{"name": "get_weather"}', "{}"),
        ]
        for text, expected_args in cases:
            with self.subTest(text=text):
                tool_calls, _, finish_reason = self.chat._process_tool_calls(
                    text=text,
                    tools=tools,
                    finish_reason={"type": "stop", "matched": None},
                    tool_choice="required",
                )
                self.assertEqual(len(tool_calls), 1)
                self.assertEqual(tool_calls[0].function.name, "get_weather")
                self.assertEqual(tool_calls[0].function.arguments, expected_args)
                self.assertEqual(finish_reason["type"], "tool_calls")

        finish_reason = {"type": "stop", "matched": None}
        with self.assertLogs(
            "sglang.srt.entrypoints.openai.serving_chat", level="ERROR"
        ):
            tool_calls, remaining, finish_reason = self.chat._process_tool_calls(
                text='["get_weather"]',
                tools=tools,
                finish_reason=finish_reason,
                tool_choice="required",
            )
        self.assertIsNone(tool_calls)
        self.assertEqual(remaining, '["get_weather"]')
        self.assertEqual(finish_reason["type"], "stop")

    def test_required_tool_choice_rejects_conflicting_output_constraint(self):
        """response_format and a forced tool call cannot both be honored: the
        tool-call constraint was dropped with only a warning, so the model was
        constrained to a shape that can never contain a tool call."""
        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        conflicting = [
            {"type": "json_object"},
            {
                "type": "json_schema",
                "json_schema": {"name": "a", "schema": {"type": "object"}},
            },
        ]
        for tool_choice in (
            "required",
            ToolChoice(function=ToolChoiceFuncName(name="get_weather")),
        ):
            for constraint, response_format in itertools.product(
                (("structural_tag", None), ("json_schema", {"type": "array"})),
                conflicting,
            ):
                with self.subTest(
                    tool_choice=tool_choice,
                    rf=response_format["type"],
                    constraint=constraint,
                ):
                    request = ChatCompletionRequest(
                        model="x",
                        messages=[{"role": "user", "content": "hi"}],
                        tools=tools,
                        tool_choice=tool_choice,
                        response_format=response_format,
                    )
                    with self.assertRaises(ValueError) as ctx:
                        request.to_sampling_params(
                            stop=[],
                            model_generation_config={},
                            tool_call_constraint=constraint,
                        )
                    self.assertIn("cannot be combined", str(ctx.exception))

    def test_required_tool_choice_overrides_conflicting_response_format(self):
        """A forced tool call produces a tool_calls message with no content,
        so response_format has nothing left to constrain: the tool-call
        constraint wins and response_format is dropped with a warning
        (OpenAI behavior), instead of rejecting the request."""
        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        constraint = ("json_schema", {"type": "array"})
        conflicting = [
            {"type": "json_object"},
            {
                "type": "json_schema",
                "json_schema": {"name": "a", "schema": {"type": "object"}},
            },
        ]
        for tool_choice in (
            "required",
            ToolChoice(function=ToolChoiceFuncName(name="get_weather")),
        ):
            for response_format in conflicting:
                with self.subTest(tool_choice=tool_choice, rf=response_format["type"]):
                    request = ChatCompletionRequest(
                        model="x",
                        messages=[{"role": "user", "content": "hi"}],
                        tools=tools,
                        tool_choice=tool_choice,
                        response_format=response_format,
                    )
                    with self.assertLogs(
                        "sglang.srt.entrypoints.openai.protocol", level="WARNING"
                    ) as logs:
                        sampling_params = request.to_sampling_params(
                            stop=[],
                            model_generation_config={},
                            tool_call_constraint=constraint,
                            is_kimi_k3=True,
                        )
                    self.assertIn("ignoring response_format", "\n".join(logs.output))
                    self.assertEqual(
                        sampling_params["json_schema"], '{"type": "array"}'
                    )
                    self.assertIsNone(sampling_params.get("structural_tag"))

    def test_required_tool_choice_still_rejects_regex_and_ebnf(self):
        """regex/ebnf are explicit output constraints with no OpenAI
        equivalent: silently dropping one would be surprising, so a forced
        tool call combined with either stays a hard error."""
        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        for extra in ({"regex": "a+"}, {"ebnf": 'root ::= "a"'}):
            with self.subTest(extra=extra):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "hi"}],
                    tools=tools,
                    tool_choice="required",
                    **extra,
                )
                with self.assertRaises(ValueError) as ctx:
                    request.to_sampling_params(
                        stop=[],
                        model_generation_config={},
                        tool_call_constraint=("json_schema", {"type": "array"}),
                    )
                self.assertIn("cannot be combined", str(ctx.exception))

    def test_auto_tool_choice_keeps_response_format_without_raising(self):
        """ "auto" means the model need not call a tool, so dropping the
        tool-call constraint still leaves a satisfiable request."""
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            tool_choice="auto",
            response_format={"type": "json_object"},
        )
        sampling_params = request.to_sampling_params(
            stop=[],
            model_generation_config={},
            tool_call_constraint=("structural_tag", None),
        )
        self.assertEqual(sampling_params["json_schema"], '{"type": "object"}')

    def test_kimi_k2_streaming_tool_call_id_with_history(self):
        """Ensure streaming first chunk tool_call.id increase with tool calls history for kimi_k2 parser."""

        # Force kimi_k2 parser
        self.chat.tool_call_parser = "kimi_k2"

        # Prepare request with tool calls history
        req = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": "What's the weather today in paris?"},
                {
                    "role": "assistant",
                    "content": "Let me do some search first.",
                    "tool_calls": [
                        {
                            "id": "functions.get_weather:0",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Paris"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "content": "It's rainy in paris now.",
                    "tool_call_id": "functions.get_weather:0",
                },
                {
                    "role": "assistant",
                    "content": "It's rainy now.",
                },
                {
                    "role": "user",
                    "content": "What about LA?",
                },
            ],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            stream=True,
        )

        # Patch FunctionCallParser used inside _process_tool_call_stream
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
        ) as ParserMock:
            parser_instance = ParserMock.return_value

            # First call returns one ToolCallItem-like chunk (with name)
            first_chunk_call = Mock()
            # Kimi-K2 series models might generate fixed number tool_indx,
            # ignoring the tool calls history and mess up all the following tool calls
            first_chunk_call.tool_index = 0
            first_chunk_call.name = "get_weather"
            first_chunk_call.parameters = ""
            parser_instance.parse_stream_segments.side_effect = [
                [("", [first_chunk_call])],
                [("", [])],
            ]

            async def collect_first_tool_chunk():
                gen = self.chat._process_tool_call_stream(
                    index=0,
                    delta="irrelevant",
                    parser_dict={},
                    content={"meta_info": {"id": "chatcmpl-test"}},
                    request=req,
                    has_tool_calls={},
                    created=123,
                )
                # Get first yielded SSE line
                line = None
                async for emitted in gen:
                    line = emitted
                    break
                return line

            loop = get_or_create_event_loop()
            line = loop.run_until_complete(collect_first_tool_chunk())
            self.assertIsNotNone(line)
            self.assertTrue(line.startswith("data: "))

            payload = json.loads(line[len("data: ") :])
            self.assertEqual(payload["created"], 123)
            tool_calls = payload["choices"][0]["delta"]["tool_calls"]
            self.assertEqual(tool_calls[0]["id"], "functions.get_weather:1")

    def test_tool_call_stream_keeps_generation_order_within_a_delta(self):
        """Text after a call in the same delta is sent after that call."""
        self.chat.tool_call_parser = "glm47"
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            stream=True,
        )
        delta = (
            "Sure.<tool_call>get_weather<arg_key>city</arg_key>"
            "<arg_value>Paris</arg_value></tool_call> Done."
        )

        async def collect():
            return [
                line
                async for line in self.chat._process_tool_call_stream(
                    index=0,
                    delta=delta,
                    parser_dict={},
                    content={"meta_info": {"id": "chatcmpl-test"}},
                    request=req,
                    has_tool_calls={},
                    created=0,
                )
            ]

        lines = get_or_create_event_loop().run_until_complete(collect())
        order = []
        for line in lines:
            message = json.loads(line[len("data: ") :])["choices"][0]["delta"]
            part = message["content"] or "<call>"
            if not order or part != order[-1]:
                order.append(part)
        self.assertEqual(order, ["Sure.", "<call>", " Done."])

    def test_ling3_stream_keeps_text_and_calls_in_wire_order(self):
        self.chat.tool_call_parser = "ling3"
        req = ChatCompletionRequest(
            model="ling",
            messages=[{"role": "user", "content": "test"}],
            tools=[
                {"type": "function", "function": {"name": "get_date"}},
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                },
            ],
            stream=True,
        )
        zero_arg_call = "<tool_call>get_date</tool_call>"
        arg_call = (
            "<tool_call>get_weather\n"
            "<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
        )

        async def read_stream(chunks):
            parsers, has_calls = {}, {}
            order, arguments, completed_before_content = [], {}, set()
            for i, chunk in enumerate(chunks):
                async for line in self.chat._process_tool_call_stream(
                    index=0,
                    delta=chunk,
                    parser_dict=parsers,
                    content={"meta_info": {"id": "chatcmpl-test"}},
                    request=req,
                    has_tool_calls=has_calls,
                    created=123,
                    flush=i == len(chunks) - 1,
                ):
                    delta = json.loads(line.removeprefix("data: "))["choices"][0][
                        "delta"
                    ]
                    if delta.get("content"):
                        # Every prior call must have complete JSON arguments
                        # before any subsequent content delta arrives.
                        for raw in arguments.values():
                            json.loads(raw)
                        completed_before_content.update(arguments)
                        order.extend(delta["content"])
                    for item in delta.get("tool_calls") or []:
                        index, fn = item["index"], item["function"]
                        self.assertNotIn(index, completed_before_content)
                        if fn.get("name"):
                            order.append((index, fn["name"]))
                        arguments[index] = arguments.get(index, "") + fn["arguments"]
            return order, arguments

        cases = [
            (
                f"A \n{arg_call}B{zero_arg_call}尾文 <tool_",
                ["A", (0, "get_weather"), "B", (1, "get_date"), *"尾文 <tool_"],
                {0: '{"city": "Paris"}', 1: "{}"},
            ),
            (
                f"{zero_arg_call}Done.\n",
                [(0, "get_date"), *"Done.\n"],
                {0: "{}"},
            ),
        ]
        for wire, expected_order, expected_args in cases:
            for chunks in ([wire], list(wire)):
                with self.subTest(wire=wire, chunks=chunks):
                    order, arguments = get_or_create_event_loop().run_until_complete(
                        read_stream(chunks)
                    )
                    self.assertEqual(order, expected_order)
                    self.assertEqual(arguments, expected_args)

    def test_dpsk_v32_encoding_path(self):
        """Test DeepSeek V3.2 encoding path detection and application."""
        from sglang.srt.parser.template_manager import TemplateManager

        # Only mock the fields that _use_dpsk_v32_encoding() actually reads:
        # tokenizer.chat_template and hf_config.architectures
        tm = _MockTokenizerManager()

        mock_hf_config = Mock()
        mock_hf_config.architectures = ["DeepseekV32ForCausalLM"]
        mock_hf_config.to_dict.return_value = {}
        tm.model_config.hf_config = mock_hf_config

        # Case 1: No chat template + DeepSeek V3.2 arch -> should use dsv32 encoding
        tm.tokenizer.chat_template = None
        serving_chat = OpenAIServingChat(tm, TemplateManager())
        self.assertEqual(serving_chat.chat_encoding_spec, "dsv32")

        # Case 2: Chat template exists -> should NOT use dsv32 encoding
        tm.tokenizer.chat_template = "some template"
        serving_chat = OpenAIServingChat(tm, TemplateManager())
        self.assertIsNone(serving_chat.chat_encoding_spec)

        # Case 3: Not DeepSeek V3.2 architecture -> should NOT use dsv32 encoding
        tm.tokenizer.chat_template = None
        mock_hf_config.architectures = ["LlamaForCausalLM"]
        serving_chat = OpenAIServingChat(tm, TemplateManager())
        self.assertIsNone(serving_chat.chat_encoding_spec)

        # Case 4: DeepseekV4 arch -> always dsv4, even with chat_template
        # (release ships a stale V3 jinja we deliberately override).
        mock_hf_config.architectures = ["DeepseekV4ForCausalLM"]
        for chat_template in ("stale v3 jinja", None):
            tm.tokenizer.chat_template = chat_template
            self.assertEqual(
                resolve_chat_encoding_spec(
                    hf_config=mock_hf_config, tokenizer=tm.tokenizer
                ),
                "dsv4",
            )

    def test_kimi_k3_encoding_detection(self):
        from sglang.srt.parser.template_manager import TemplateManager

        tm = _MockTokenizerManager()
        tm.model_config.hf_config.architectures = ["KimiK3ForConditionalGeneration"]
        serving_chat = _make_k3_test_chat(tm, TemplateManager())
        self.assertEqual(serving_chat.chat_encoding_spec, "kimi_k3")

        tm.model_config.hf_config.architectures = ["LlamaForCausalLM"]
        tm.server_args.tool_call_parser = "kimi_k3"
        serving_chat = _make_k3_test_chat(tm, TemplateManager())
        self.assertEqual(serving_chat.chat_encoding_spec, "kimi_k3")

    def test_template_messages_thinking_replay(self):
        from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
        from sglang.srt.entrypoints.anthropic.serving import AnthropicServing
        from sglang.srt.parser.beam import BeamReasoningDetector
        from sglang.srt.parser.reasoning_parser import Glm45Detector

        request = AnthropicMessagesRequest(
            model="x",
            max_tokens=32,
            messages=[
                {"role": "user", "content": "Hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Consider the question."},
                        {"type": "text", "text": "Hello."},
                    ],
                },
                {"role": "user", "content": "Continue"},
            ],
        )
        reads, content_only = (
            "{{ messages[1].reasoning_content }}",
            "{{ messages[1].content }}",
        )
        cases = [
            (reads, None, None, True),
            ("{{ messages[1]['reasoning_content'] }}", None, None, True),
            ("{{ messages[1].get('reasoning_content') }}", None, None, True),
            (content_only, None, None, False),
            ("{# reasoning_content #}" + content_only, None, None, False),
            (content_only, reads, None, True),
            (reads, content_only, None, False),
            (reads, None, "chatml", False),
        ]
        for (template, default, conversation, native), detector in itertools.product(
            cases, (BeamReasoningDetector, Glm45Detector)
        ):
            with self.subTest(
                template=template,
                default=default,
                conversation=conversation,
                detector=detector.__name__,
            ):
                self.tm.tokenizer.chat_template = template
                self.template_manager.chat_template_name = conversation
                defaults = None if default is None else {"chat_template": default}
                with get_context().override_server_args(
                    default_chat_template_kwargs=defaults
                ):
                    chat = OpenAIServingChat(self.tm, self.template_manager)
                chat.chat_encoding_spec = None
                chat._reasoning_detector = detector()
                converted = AnthropicServing(chat)._convert_to_chat_completion_request(
                    request
                )
                assistant = converted.messages[1]
                if native:
                    self.assertEqual(
                        assistant.reasoning_content, "Consider the question."
                    )
                    self.assertEqual(assistant.content, "Hello.")
                else:
                    self.assertIsNone(assistant.reasoning_content)
                    self.assertIn("Consider the question.", assistant.content[0].text)

    # ------------- dsv4 task -------------

    def test_custom_encoders_own_reasoning_history(self):
        """Custom encodings take reasoning history natively.

        The alternative splices a detector's markers into content, which an
        encoder that frames its own channels turns into visible raw markers.
        A new spec must not silently default to that path.
        """
        for spec in _CHAT_ENCODING_SPECS:
            with self.subTest(chat_encoding_spec=spec):
                self.chat.chat_encoding_spec = spec
                self.assertTrue(self.chat.supports_native_reasoning_history())

        # The HF chat-template path keeps the wrap-into-content behaviour.
        _use_chat_encoding(self.chat, None)
        self.assertFalse(self.chat.supports_native_reasoning_history())

    def test_dsv4_task_field_schema(self):
        """Top-level `task` accepts the 6 DS task tokens and rejects others."""
        for valid in ("action", "query", "authority", "domain", "title", "read_url"):
            req = ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "hi"}],
                task=valid,
            )
            self.assertEqual(req.task, valid)

        # None / unset is fine
        self.assertIsNone(self.basic_req.task)

        # Bogus value rejected at validation time
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            ChatCompletionRequest(
                model="x",
                messages=[{"role": "user", "content": "hi"}],
                task="bogus",
            )

    def test_streaming_abort_yields_error(self):
        """Test that an abort finish reason during streaming correctly yields an error and stops."""
        err_msg = "Aborted by scheduler"
        err_code = HTTPStatus.INTERNAL_SERVER_ERROR

        async def _mock_generate_abort():
            yield {
                "text": "Partial ",
                "meta_info": {
                    "id": "chatcmpl-test",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cached_tokens": 0,
                    "finish_reason": {
                        "type": "abort",
                        "status_code": err_code,
                        "message": err_msg,
                    },
                    "output_token_logprobs": [],
                    "output_token_logprobs_length": 0,
                    "output_top_logprobs": [],
                },
                "index": 0,
            }

        self.tm.generate_request.return_value = _mock_generate_abort()

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            temperature=0.7,
            max_tokens=100,
            stream=True,
            logprobs=True,
            top_logprobs=5,
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            # Create a mock conversation object
            conv_ins = Mock()
            conv_ins.get_prompt.return_value = "Test prompt"
            conv_mock.return_value = conv_ins

            adapted_request, _ = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )

            async def run_stream():
                chunks = []
                try:
                    async for chunk in self.chat._generate_chat_stream(
                        adapted_request, req, self.fastapi_request
                    ):
                        chunks.append(chunk)
                except Exception as e:
                    print(f"Error during stream iteration: {e}")
                return chunks

        loop = get_or_create_event_loop()
        chunks = loop.run_until_complete(run_stream())

        error_chunk_data = None
        for c in chunks:
            if "error" in c:
                error_chunk_data = json.loads(c[len("data: ") :])
                break
        self.assertIsNotNone(error_chunk_data, "Error chunk not found in stream")
        self.assertEqual(error_chunk_data["error"]["message"], err_msg)
        self.assertEqual(error_chunk_data["error"]["code"], err_code.value)

        # Ensure the stream stops after the abort error
        # The last chunk should be "data: [DONE]\n\n"
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")

        # Check that there is an error chunk and a DONE chunk
        self.assertEqual(len(chunks), 2)
        self.assertIn("error", chunks[0])

    def test_streaming_abort_with_ids_enabled(self):
        """Test that a terminal abort with input/output ids enabled yields only an error and [DONE]."""
        err_msg = "Aborted by scheduler"
        err_code = HTTPStatus.INTERNAL_SERVER_ERROR

        async def _mock_generate_abort():
            yield {
                "text": "Partial ",
                "prompt_token_ids": [4, 5, 6],
                "output_ids": [1, 2, 3],
                "meta_info": {
                    "id": "chatcmpl-test",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cached_tokens": 0,
                    "finish_reason": {
                        "type": "abort",
                        "status_code": err_code,
                        "message": err_msg,
                    },
                    "output_token_logprobs": None,
                    "output_top_logprobs": None,
                },
                "index": 0,
            }

        self.tm.generate_request.return_value = _mock_generate_abort()

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            temperature=0.7,
            max_tokens=100,
            stream=True,
            return_input_ids_in_sglext=True,
            return_output_ids_in_sglext=True,
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            conv_ins = Mock()
            conv_ins.get_prompt.return_value = "Test prompt"
            conv_mock.return_value = conv_ins

            adapted_request, _ = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )

            async def run_stream():
                chunks = []
                try:
                    async for chunk in self.chat._generate_chat_stream(
                        adapted_request, req, self.fastapi_request
                    ):
                        chunks.append(chunk)
                except Exception as e:
                    print(f"Error during stream iteration: {e}")
                return chunks

        loop = get_or_create_event_loop()
        chunks = loop.run_until_complete(run_stream())

        # Exactly one error chunk followed by [DONE]; no sglext ids leak.
        self.assertIn("error", chunks[0])
        self.assertEqual(chunks[1], "data: [DONE]\n\n")
        self.assertFalse(
            any("input_ids" in c or "output_ids" in c for c in chunks),
            "sglext ids event leaked after abort error",
        )

        error_chunk_data = json.loads(chunks[0][len("data: ") :])
        self.assertEqual(error_chunk_data["error"]["message"], err_msg)
        self.assertEqual(error_chunk_data["error"]["code"], err_code.value)

    def test_streaming_error_abort_still_finalizes_other_choices(self):
        """An error abort ends generation but still runs finalization, so a
        sibling choice's finish chunk and the usage chunk follow the error."""
        err_code = HTTPStatus.SERVICE_UNAVAILABLE

        async def _mock_generate():
            yield {
                "text": "hello",
                "prompt_token_ids": [4, 5, 6],
                "output_ids": [1, 2],
                "meta_info": {
                    "id": "chatcmpl-multi-abort",
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop"},
                    "output_token_logprobs": None,
                    "output_top_logprobs": None,
                },
                "index": 0,
            }
            yield {
                "text": "partial",
                "prompt_token_ids": [4, 5, 6],
                "output_ids": [7],
                "meta_info": {
                    "id": "chatcmpl-multi-abort",
                    "prompt_tokens": 3,
                    "completion_tokens": 1,
                    "cached_tokens": 0,
                    "finish_reason": {
                        "type": "abort",
                        "status_code": err_code,
                        "message": "Aborted by scheduler",
                    },
                    "output_token_logprobs": None,
                    "output_top_logprobs": None,
                },
                "index": 1,
            }

        self.tm.generate_request.return_value = _mock_generate()

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            max_tokens=100,
            n=2,
            stream=True,
            stream_options={"include_usage": True},
            return_input_ids_in_sglext=True,
            return_output_ids_in_sglext=True,
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            conv_ins = Mock()
            conv_ins.get_prompt.return_value = "Test prompt"
            conv_mock.return_value = conv_ins

            adapted_request, _ = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )
            chunks = self._run_chat_stream(adapted_request, req)

        error_idx = next(i for i, c in enumerate(chunks) if "error" in c)
        after_error = self._parse_chunks(chunks[error_idx + 1 :])

        finish_reasons = [
            choice["finish_reason"]
            for c in after_error
            for choice in c.get("choices", [])
            if choice.get("finish_reason") is not None
        ]
        self.assertEqual(finish_reasons, ["stop"])
        self.assertTrue(
            any(c.get("usage") is not None for c in after_error),
            "usage chunk dropped after error abort",
        )

    def test_truncated_response_template_call_keeps_stop_without_arguments(self):
        self.chat.tool_call_parser = "response_template"
        self.tm.tokenizer.response_template = _RESPONSE_TEMPLATE
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            stream=True,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        )
        request._response_parser_prefix = "<assistant>"

        async def generate():
            yield {
                "text": '<call:get_weather>{"city":',
                "meta_info": {
                    "id": "chatcmpl-truncated-call",
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "cached_tokens": 0,
                    "reasoning_tokens": 0,
                    "finish_reason": {"type": "stop", "matched": "CUSTOM_STOP"},
                },
                "index": 0,
            }

        self.tm.generate_request = Mock(return_value=generate())
        adapted_request = GenerateReqInput(
            text="<assistant>",
            sampling_params={},
            stream=True,
        )

        chunks = self._run_chat_stream(adapted_request, request)
        parsed = self._parse_chunks(chunks)
        arguments = "".join(
            tool_call["function"]["arguments"]
            for chunk in parsed
            for choice in chunk.get("choices", [])
            for tool_call in choice.get("delta", {}).get("tool_calls", [])
        )
        finish = next(
            choice
            for chunk in parsed
            for choice in chunk.get("choices", [])
            if choice.get("finish_reason") is not None
        )

        self.assertEqual(arguments, "")
        self.assertEqual(finish["finish_reason"], "stop")
        self.assertEqual(finish["matched_stop"], "CUSTOM_STOP")

    def _run_chat_stream(self, adapted_request, req):
        async def run_stream():
            chunks = []
            async for chunk in self.chat._generate_chat_stream(
                adapted_request, req, self.fastapi_request
            ):
                chunks.append(chunk)
            return chunks

        return get_or_create_event_loop().run_until_complete(run_stream())

    def _parse_chunks(self, chunks):
        parsed = []
        for c in chunks:
            if c.startswith("data: ") and c != "data: [DONE]\n\n":
                parsed.append(json.loads(c[len("data: ") :]))
        return parsed

    def test_streaming_created_is_stable_across_chunks(self):
        for spec in (None, "inkling"):
            with self.subTest(spec=spec):
                if spec == "inkling":
                    self._stream_inkling_output_in_two_chunks()
                self._assert_streaming_created_is_stable()

    def _stream_inkling_output_in_two_chunks(self):
        from sglang.srt.parser.inkling_renderer import load_tml_renderers

        tokenizer = load_tml_renderers().tokenizer
        output_ids = [
            tokenizer.encode_special("message_model"),
            tokenizer.encode_special("content_text"),
            *tokenizer.encode_ordinary("Hello there"),
            tokenizer.encode_special("end_message"),
        ]

        async def generate():
            for count, finish in (
                (len(output_ids) - 1, None),
                (len(output_ids), {"type": "stop", "matched": None}),
            ):
                yield {
                    "text": "",
                    "output_ids": output_ids[:count],
                    "index": 0,
                    "meta_info": {
                        "id": "chatcmpl-inkling",
                        "prompt_tokens": 2,
                        "completion_tokens": count,
                        "cached_tokens": 0,
                        "finish_reason": finish,
                    },
                }

        self.chat.chat_encoding_spec = "inkling"
        self.chat.reasoning_parser = "inkling"
        self.chat.tool_call_parser = "inkling"
        self.tm.tokenizer = None
        self.chat._encoding_adapter = self.chat._build_chat_encoding_adapter()
        self.tm.generate_request.return_value = generate()

    def _assert_streaming_created_is_stable(self):
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            stream=True,
            stream_options={"include_usage": True},
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.time.time",
            side_effect=[100, 101, 102, 103],
        ) as current_time:
            chunks = self._run_chat_stream(Mock(), req)

        parsed = self._parse_chunks(chunks)
        self.assertGreater(len(parsed), 1)
        identities = {
            (chunk["id"], chunk["created"], chunk["model"]) for chunk in parsed
        }
        self.assertEqual(len(identities), 1)
        response_id, created, model = identities.pop()
        self.assertTrue(response_id)
        self.assertEqual((created, model), (100, "x"))
        self.assertTrue(
            any(not chunk["choices"] and chunk.get("usage") for chunk in parsed)
        )
        current_time.assert_called_once_with()

    async def _collect_stream_content(self, content, choice_logprobs, req):
        chunks = []
        async for chunk in self.chat._generate_stream_content(
            content=content,
            index=0,
            request=req,
            created=123,
            stream_offsets={},
            reasoning_parser_dict={},
            parser_dict={},
            has_tool_calls={},
            choice_logprobs=choice_logprobs,
            finish_reason_type="stop",
            continuous_usage_stats=False,
            prompt_tokens={0: 5},
            reasoning_tokens={0: 0},
            completion_tokens={0: 1},
        ):
            chunks.append(chunk)
        return chunks

    def test_streaming_top_logprobs_follow_each_token_in_chunk(self):
        """Each token of a multi-token streaming chunk keeps its own alternatives."""
        content = {
            "meta_info": {
                "output_token_logprobs": [
                    (-0.1, 1, "a"),
                    (-0.2, 2, "b"),
                    (-0.3, 3, "c"),
                ],
                "output_top_logprobs": [
                    [(-0.1, 1, "a"), (-2.0, 9, "x")],
                    [(-0.2, 2, "b"), (-3.0, 8, "y")],
                    [(-0.3, 3, "c"), (-4.0, 7, "z")],
                ],
            },
        }
        choice_logprobs = self.chat._process_streaming_logprobs(content, 1, 3)
        tokens = [entry.token for entry in choice_logprobs.content]
        alternatives = [
            [top.token for top in entry.top_logprobs]
            for entry in choice_logprobs.content
        ]
        self.assertEqual(tokens, ["b", "c"])
        self.assertEqual(alternatives, [["b", "y"], ["c", "z"]])

    def test_streaming_logprobs_attached_with_reasoning_parser(self):
        """Logprobs must ride on the reasoning chunk when a reasoning parser is active."""
        self.chat.reasoning_parser = "qwen3"

        content = {
            "text": "thinking...",
            "meta_info": {
                "id": "chatcmpl-reasoning",
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "cached_tokens": 0,
                "finish_reason": {"type": "stop", "matched": None},
                "output_token_logprobs": [(0.1, 1, "think"), (0.2, 2, "ing")],
                "output_top_logprobs": [],
                "output_token_logprobs_length": 2,
            },
            "index": 0,
        }
        choice_logprobs = self.chat._process_streaming_logprobs(
            content, 0, 2
        ).model_dump()

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            stream=True,
            logprobs=True,
            separate_reasoning=True,
        )

        with patch.object(self.chat, "_process_reasoning_stream") as proc_mock:
            proc_mock.return_value = ("Let me think", "")
            chunks = get_or_create_event_loop().run_until_complete(
                self._collect_stream_content(content, choice_logprobs, req)
            )

        parsed = self._parse_chunks(chunks)
        reasoning_chunks = [
            c
            for c in parsed
            if c["choices"][0]["delta"].get("reasoning_content") is not None
        ]
        self.assertTrue(
            reasoning_chunks, "reasoning_parser did not emit a reasoning_content chunk"
        )
        logprob_chunks = [
            c for c in parsed if c["choices"][0].get("logprobs") is not None
        ]
        self.assertTrue(
            logprob_chunks,
            "logprobs dropped: no chunk carried logprobs with reasoning_parser active",
        )

    def test_streaming_logprobs_flushed_when_tool_parser_buffers_delta(self):
        """Logprobs must be flushed on a standalone chunk when the tool parser emits no content delta."""
        self.chat.tool_call_parser = "hermes"

        content = {
            "text": "(<",
            "meta_info": {
                "id": "chatcmpl-tool",
                "prompt_tokens": 5,
                "completion_tokens": 1,
                "cached_tokens": 0,
                "finish_reason": {"type": "stop", "matched": None},
                "output_token_logprobs": [(0.3, 9, "(<")],
                "output_top_logprobs": [],
                "output_token_logprobs_length": 1,
            },
            "index": 0,
        }
        choice_logprobs = self.chat._process_streaming_logprobs(
            content, 0, 1
        ).model_dump()

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            stream=True,
            logprobs=True,
        )

        async def _empty_tool_stream(*args, **kwargs):
            return
            yield  # make it an async generator

        with patch.object(self.chat, "_process_tool_call_stream", _empty_tool_stream):
            chunks = get_or_create_event_loop().run_until_complete(
                self._collect_stream_content(content, choice_logprobs, req)
            )

        parsed = self._parse_chunks(chunks)
        logprob_chunks = [
            c for c in parsed if c["choices"][0].get("logprobs") is not None
        ]
        self.assertTrue(
            logprob_chunks,
            "logprobs dropped: no flush chunk carried logprobs when tool parser buffered the delta",
        )

    def test_streaming_logprobs_not_flushed_on_empty_delta_step_without_parser(self):
        """With no parser active, an empty-delta step must not emit a standalone
        empty-delta logprobs chunk — clients expect each chunk to carry real
        content/reasoning/tool_calls or a finish_reason."""
        self.chat.reasoning_parser = None
        self.chat.tool_call_parser = None

        async def _mock_generate():
            yield {
                "text": "",
                "meta_info": {
                    "id": "chatcmpl-empty",
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop", "matched": None},
                    "output_token_logprobs": [(0.5, 7, "")],
                    "output_top_logprobs": [],
                    "output_token_logprobs_length": 1,
                },
                "index": 0,
            }

        self.tm.generate_request.return_value = _mock_generate()

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            stream=True,
            logprobs=True,
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            conv_ins = Mock()
            conv_ins.get_prompt.return_value = "Test prompt"
            conv_mock.return_value = conv_ins
            adapted_request, _ = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )
            chunks = self._run_chat_stream(adapted_request, req)

        parsed = self._parse_chunks(chunks)
        empty_logprob_chunks = [
            c
            for c in parsed
            if c["choices"][0].get("logprobs") is not None
            and not c["choices"][0]["delta"].get("content")
            and not c["choices"][0]["delta"].get("reasoning_content")
            and not c["choices"][0]["delta"].get("tool_calls")
            and not c["choices"][0].get("finish_reason")
        ]
        self.assertFalse(
            empty_logprob_chunks,
            "empty-delta logprobs chunk emitted without a parser; would break client chunk-shape assumptions",
        )

    def test_non_streaming_extension_fields_emit_sglext_without_meta_info(self):
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            max_tokens=100,
            return_meta_info=False,
            return_routed_experts=True,
            return_cached_tokens_details=True,
        )
        ret = [
            {
                "text": "Cached response",
                "meta_info": {
                    "id": "chatcmpl-cache-test",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cached_tokens": 6,
                    "cached_tokens_details": {
                        "device": 4,
                        "host": 1,
                        "storage": 1,
                        "storage_backend": "file",
                    },
                    "routed_experts": "cm91dGUtYQ==",
                    "finish_reason": {"type": "stop", "matched": None},
                    "weight_version": "default",
                },
            }
        ]

        response = self.chat._build_chat_response(req, ret, 1234567890)

        self.assertIsNotNone(response.sglext)
        self.assertEqual(response.sglext.routed_experts, "cm91dGUtYQ==")
        self.assertEqual(
            response.sglext.cached_tokens_details.model_dump(exclude_none=True),
            {
                "device": 4,
                "host": 1,
                "storage": 1,
                "storage_backend": "file",
            },
        )
        self.assertIsNone(response.choices[0].meta_info)
        dumped_response = response.model_dump()
        self.assertIn("sglext", dumped_response)
        self.assertNotIn("meta_info", dumped_response["choices"][0])

    def test_non_streaming_meta_info_omits_response_level_routed_experts(self):
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            max_tokens=100,
            n=2,
            return_meta_info=True,
            return_routed_experts=True,
        )
        ret = [
            {
                "text": f"Response {index}",
                "meta_info": {
                    "id": "chatcmpl-meta-test",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cached_tokens": index,
                    "routed_experts": routed_experts,
                    "finish_reason": {"type": "stop", "matched": None},
                    "weight_version": "default",
                },
            }
            for index, routed_experts in enumerate(["cm91dGUtYQ==", "cm91dGUtYg=="])
        ]

        response = self.chat._build_chat_response(req, ret, 1234567890)

        self.assertIsNone(
            response.sglext,
            "sglext is absent only when routed_experts is the sole extension",
        )
        self.assertEqual(
            [choice.meta_info for choice in response.choices],
            [ret_item["meta_info"] for ret_item in ret],
        )
        dumped_response = response.model_dump()
        self.assertNotIn("sglext", dumped_response)
        self.assertEqual(
            [choice["meta_info"] for choice in dumped_response["choices"]],
            [ret_item["meta_info"] for ret_item in ret],
        )
        serialized_response = json.dumps(dumped_response)
        self.assertEqual(serialized_response.count('"routed_experts"'), 2)

    def test_returned_meta_info_omits_theoretical_cache_result(self):
        """return_meta_info must not expose the shared ledger to one caller."""
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            max_tokens=100,
            return_meta_info=True,
        )
        ret = [_spec_result(0)]
        ret[0]["meta_info"]["cache_gt"] = {
            "st": "ok",
            "p": 1922,
            "h": 1792,
            "c": 256,
            "h1": 1792,
            "m5": 1536,
        }

        response = self.chat._build_chat_response(req, ret, 1234567890)

        meta_info = response.choices[0].meta_info
        self.assertEqual(meta_info["prompt_tokens"], 10)
        self.assertNotIn("cache_gt", meta_info)
        self.assertNotIn("cache_gt", response.model_dump_json())

    def test_non_streaming_meta_info_preserves_cache_and_spec_in_sglext(self):
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            max_tokens=100,
            n=2,
            return_meta_info=True,
            return_routed_experts=True,
            return_cached_tokens_details=True,
            return_spec_tokens_details=True,
        )
        routed_experts = ["cm91dGUtYQ==", "cm91dGUtYg=="]
        ret = [_spec_result(index) for index in range(2)]
        for index, ret_item in enumerate(ret):
            ret_item["meta_info"].update(
                {
                    "cached_tokens_details": {
                        "device": 4 - index,
                        "host": index,
                    },
                    "routed_experts": routed_experts[index],
                }
            )

        response = self.chat._build_chat_response(req, ret, 1234567890)

        self.assertIsNotNone(response.sglext)
        self.assertIsNone(response.sglext.routed_experts)
        self.assertEqual(
            response.sglext.cached_tokens_details.model_dump(exclude_none=True),
            {"device": 4, "host": 0},
        )
        self.assertEqual(
            [item.spec_cap_length for item in response.sglext.spec_tokens_details],
            [1.0, 2.0],
        )
        self.assertEqual(
            [choice.meta_info for choice in response.choices],
            [ret_item["meta_info"] for ret_item in ret],
        )
        dumped_response = response.model_dump()
        self.assertIn("sglext", dumped_response)
        self.assertIn("spec_tokens_details", dumped_response["sglext"])
        self.assertNotIn("routed_experts", dumped_response["sglext"])
        self.assertEqual(
            dumped_response["sglext"]["cached_tokens_details"],
            {"device": 4, "host": 0},
        )
        serialized_response = json.dumps(dumped_response)
        self.assertEqual(serialized_response.count('"routed_experts"'), 2)

    def test_parallel_sampling_returns_spec_details_per_choice(self):
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            max_tokens=100,
            n=2,
            return_spec_tokens_details=True,
        )
        ret = [_spec_result(index) for index in range(2)]

        response = self.chat._build_chat_response(req, ret, 1234567890)

        details = response.sglext.spec_tokens_details
        self.assertEqual([item.spec_cap_length for item in details], [1.0, 2.0])
        self.assertEqual(
            [item.spec_cap_lens_histogram for item in details],
            [[0, 1], [1, 1]],
        )

        single_req = req.model_copy(update={"n": 1})
        single_response = self.chat._build_chat_response(
            single_req, ret[:1], 1234567890
        )
        self.assertEqual(
            single_response.sglext.spec_tokens_details.spec_cap_length,
            1.0,
        )

    def test_non_streaming_chat_response_returns_requested_token_ids_and_meta_info(
        self,
    ):
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            return_prompt_token_ids=True,
            return_token_ids=True,
            return_meta_info=True,
        )
        ret = [
            {
                "text": "Answer",
                "output_ids": [21, 22],
                "prompt_token_ids": [11, 12, 13],
                "meta_info": {
                    "id": "chatcmpl-token-ids",
                    "prompt_tokens": 3,
                    "completion_tokens": 1,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop", "matched": None},
                    "weight_version": "default",
                },
            }
        ]

        response = self.chat._build_chat_response(req, ret, created=123)
        choice = response.choices[0]

        self.assertEqual(choice.prompt_token_ids, [11, 12, 13])
        self.assertEqual(choice.response_token_ids, [21, 22])
        self.assertEqual(choice.meta_info, ret[0]["meta_info"])
        dumped_choice = response.model_dump()["choices"][0]
        self.assertEqual(dumped_choice["prompt_token_ids"], [11, 12, 13])
        self.assertEqual(dumped_choice["response_token_ids"], [21, 22])
        self.assertEqual(dumped_choice["meta_info"], ret[0]["meta_info"])

    def test_streaming_cached_tokens_details_emits_sglext(self):
        """Test that streaming chat responses emit cached token details in sglext."""

        async def _mock_generate_with_cached_tokens_details():
            yield {
                "text": "Cached response",
                "meta_info": {
                    "id": "chatcmpl-cache-test",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cached_tokens": 6,
                    "cached_tokens_details": {
                        "device": 4,
                        "host": 1,
                        "storage": 1,
                        "storage_backend": "file",
                    },
                    "finish_reason": {"type": "stop", "matched": None},
                    "output_token_logprobs": None,
                    "output_top_logprobs": None,
                },
                "index": 0,
            }

        self.tm.generate_request.return_value = (
            _mock_generate_with_cached_tokens_details()
        )

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            max_tokens=100,
            stream=True,
            return_cached_tokens_details=True,
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            conv_ins = Mock()
            conv_ins.get_prompt.return_value = "Test prompt"
            conv_mock.return_value = conv_ins

            adapted_request, _ = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )

            async def run_stream():
                chunks = []
                async for chunk in self.chat._generate_chat_stream(
                    adapted_request, req, self.fastapi_request
                ):
                    chunks.append(chunk)
                return chunks

        loop = get_or_create_event_loop()
        chunks = loop.run_until_complete(run_stream())

        sglext_chunks = []
        for chunk in chunks:
            if not chunk.startswith("data: ") or chunk.strip() == "data: [DONE]":
                continue
            data = json.loads(chunk[len("data: ") :])
            if "sglext" in data:
                sglext_chunks.append(data)

        self.assertEqual(len(sglext_chunks), 1)
        self.assertEqual(sglext_chunks[0]["choices"], [])
        self.assertEqual(
            sglext_chunks[0]["sglext"]["cached_tokens_details"],
            {
                "device": 4,
                "host": 1,
                "storage": 1,
                "storage_backend": "file",
            },
        )

    def _output_ids_ret(self, *output_ids_by_choice):
        return [
            {
                "text": "Answer",
                "prompt_token_ids": [1, 2, 3],
                "output_ids": list(output_ids),
                "meta_info": {
                    "id": "chatcmpl-output-ids",
                    "prompt_tokens": 3,
                    "completion_tokens": len(output_ids),
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop", "matched": None},
                    "weight_version": "default",
                },
            }
            for output_ids in output_ids_by_choice
        ]

    def test_non_streaming_ids_emit_sglext(self):
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            n=2,
            return_input_ids_in_sglext=True,
            return_output_ids_in_sglext=True,
        )

        response = self.chat._build_chat_response(
            req, self._output_ids_ret([5, 6, 7], [8, 9]), 123
        )

        self.assertIsNotNone(response.sglext)
        self.assertEqual(response.sglext.input_ids, [1, 2, 3])
        self.assertEqual(response.sglext.output_ids, [[5, 6, 7], [8, 9]])
        dumped = json.loads(response.model_dump_json())
        self.assertEqual(dumped["sglext"]["input_ids"], [1, 2, 3])
        self.assertEqual(dumped["sglext"]["output_ids"], [[5, 6, 7], [8, 9]])
        # None sglext fields stay stripped from the serialized response.
        self.assertNotIn("routed_experts", dumped["sglext"])

    def test_non_streaming_ids_not_returned_by_default(self):
        req = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "Hi?"}]
        )

        response = self.chat._build_chat_response(
            req, self._output_ids_ret([5, 6, 7]), 123
        )

        self.assertIsNone(response.sglext)

    def test_non_streaming_ids_server_default_enables_flag(self):
        enter_override(
            self,
            get_context().override_server_args(
                return_input_ids=True, return_output_ids=True
            ),
        )
        req = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "Hi?"}]
        )

        response = self.chat._build_chat_response(
            req, self._output_ids_ret([5, 6, 7]), 123
        )

        self.assertIsNotNone(response.sglext)
        self.assertEqual(response.sglext.input_ids, [1, 2, 3])
        self.assertEqual(response.sglext.output_ids, [[5, 6, 7]])

    def test_ids_headers_enable_flags(self):
        self.fastapi_request.headers = {
            "x-sglext-return-input-ids": "1",
            "x-sglext-return-output-ids": "1",
        }
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
        )
        processed_messages = MessageProcessingResult(
            "Test prompt",
            [1, 2, 3],
            None,
            None,
            [],
            ["</s>"],
            None,
        )

        with patch.object(
            self.chat, "_process_messages", return_value=processed_messages
        ):
            _, processed_request = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )

        self.assertTrue(processed_request.return_input_ids_in_sglext)
        self.assertTrue(processed_request.return_output_ids_in_sglext)

    def _run_output_ids_stream(
        self,
        chunk_output_ids,
        incremental,
        framed=False,
        return_raw=False,
        cached_tokens_details=None,
    ):
        """Stream chunks with incremental or cumulative output_ids;
        return parsed sglext chunks, or raw SSE strings when return_raw."""
        enter_override(
            self,
            get_context().override_server_args(
                incremental_streaming_output=incremental
            ),
        )
        if framed:
            self.fastapi_request.headers["x-sglext-ids-framed"] = "1"

        async def _mock_generate():
            for i, ids in enumerate(chunk_output_ids):
                finished = i == len(chunk_output_ids) - 1
                yield {
                    "text": "chunk",
                    "prompt_token_ids": [1, 2, 3],
                    "output_ids": list(ids),
                    "meta_info": {
                        "id": "chatcmpl-output-ids-stream",
                        "prompt_tokens": 3,
                        "completion_tokens": 1 + i,
                        "cached_tokens": 0,
                        "cached_tokens_details": cached_tokens_details,
                        "finish_reason": (
                            {"type": "stop", "matched": None} if finished else None
                        ),
                        "output_token_logprobs": None,
                        "output_top_logprobs": None,
                    },
                    "index": 0,
                }

        self.tm.generate_request.return_value = _mock_generate()

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            max_tokens=100,
            stream=True,
            return_input_ids_in_sglext=True,
            return_output_ids_in_sglext=True,
            return_cached_tokens_details=cached_tokens_details is not None,
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            conv_ins = Mock()
            conv_ins.get_prompt.return_value = "Test prompt"
            conv_mock.return_value = conv_ins

            adapted_request, _ = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )
            chunks = self._run_chat_stream(adapted_request, req)

        if return_raw:
            return chunks
        return [c for c in self._parse_chunks(chunks) if "sglext" in c]

    _SGLEXT_IDS_EVENT_PREFIX = "event: sglext_ids\ndata: "

    def test_streaming_output_ids_incremental_accumulates_deltas(self):
        sglext_chunks = self._run_output_ids_stream([[5, 6], [7]], incremental=True)

        self.assertEqual(len(sglext_chunks), 1)
        self.assertEqual(sglext_chunks[0]["choices"], [])
        # input_ids is captured once as a flat shared prompt, not accumulated.
        self.assertEqual(sglext_chunks[0]["sglext"]["input_ids"], [1, 2, 3])
        self.assertEqual(sglext_chunks[0]["sglext"]["output_ids"], [[5, 6, 7]])

    def test_streaming_output_ids_non_incremental_keeps_latest_full_list(self):
        sglext_chunks = self._run_output_ids_stream(
            [[5, 6], [5, 6, 7]], incremental=False
        )

        self.assertEqual(len(sglext_chunks), 1)
        self.assertEqual(sglext_chunks[0]["sglext"]["input_ids"], [1, 2, 3])
        self.assertEqual(sglext_chunks[0]["sglext"]["output_ids"], [[5, 6, 7]])

    def test_streaming_framed_ids_emits_named_event(self):
        raw = self._run_output_ids_stream(
            [[5, 6], [5, 6, 7]], incremental=False, framed=True, return_raw=True
        )

        named = [c for c in raw if c.startswith(self._SGLEXT_IDS_EVENT_PREFIX)]
        self.assertEqual(len(named), 1)
        payload = json.loads(named[0][len(self._SGLEXT_IDS_EVENT_PREFIX) :])
        self.assertEqual(payload["choices"], [])
        # The named event carries ONLY the id fields.
        self.assertEqual(set(payload["sglext"]), {"input_ids", "output_ids"})
        self.assertEqual(payload["sglext"]["input_ids"], [1, 2, 3])
        self.assertEqual(payload["sglext"]["output_ids"], [[5, 6, 7]])
        # All requested sglext fields were ids, so no plain sglext chunk.
        self.assertEqual([c for c in self._parse_chunks(raw) if "sglext" in c], [])

    def test_streaming_framed_splits_non_id_fields_into_plain_chunk(self):
        raw = self._run_output_ids_stream(
            [[5, 6], [5, 6, 7]],
            incremental=False,
            framed=True,
            return_raw=True,
            cached_tokens_details={"device": 2, "host": 1},
        )

        named = [c for c in raw if c.startswith(self._SGLEXT_IDS_EVENT_PREFIX)]
        self.assertEqual(len(named), 1)
        named_payload = json.loads(named[0][len(self._SGLEXT_IDS_EVENT_PREFIX) :])
        self.assertEqual(set(named_payload["sglext"]), {"input_ids", "output_ids"})

        plain_sglext = [c for c in self._parse_chunks(raw) if "sglext" in c]
        self.assertEqual(len(plain_sglext), 1)
        self.assertEqual(
            plain_sglext[0]["sglext"]["cached_tokens_details"],
            {"device": 2, "host": 1},
        )
        self.assertNotIn("input_ids", plain_sglext[0]["sglext"])
        self.assertNotIn("output_ids", plain_sglext[0]["sglext"])
        # The plain non-id chunk precedes the named ids event.
        plain_raw_idx = next(
            i
            for i, c in enumerate(raw)
            if c.startswith("data: ") and "cached_tokens_details" in c
        )
        self.assertLess(plain_raw_idx, raw.index(named[0]))

    def _run_output_ids_stream_with_graceful_abort(
        self, normal_chunks, abort_output_ids, incremental, abort_completion_tokens
    ):
        """Stream normal chunks then a graceful-abort chunk; return parsed sglext chunks."""
        enter_override(
            self,
            get_context().override_server_args(
                incremental_streaming_output=incremental
            ),
        )

        async def _mock_generate():
            generated = 0
            for ids in normal_chunks:
                generated = generated + len(ids) if incremental else len(ids)
                yield {
                    "text": "chunk",
                    "output_ids": list(ids),
                    "meta_info": {
                        "id": "chatcmpl-abort-ids-stream",
                        "prompt_tokens": 3,
                        "completion_tokens": generated,
                        "cached_tokens": 0,
                        "finish_reason": None,
                        "output_token_logprobs": None,
                        "output_top_logprobs": None,
                    },
                    "index": 0,
                }
            # Graceful abort terminal chunk (no status_code): falls through to
            # the normal finalization path.
            yield {
                "text": "chunk",
                "output_ids": list(abort_output_ids),
                "meta_info": {
                    "id": "chatcmpl-abort-ids-stream",
                    "prompt_tokens": 3,
                    "completion_tokens": abort_completion_tokens,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "abort", "message": "Aborted."},
                    "output_token_logprobs": None,
                    "output_top_logprobs": None,
                },
                "index": 0,
            }

        self.tm.generate_request.return_value = _mock_generate()

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            max_tokens=100,
            stream=True,
            return_output_ids_in_sglext=True,
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            conv_ins = Mock()
            conv_ins.get_prompt.return_value = "Test prompt"
            conv_mock.return_value = conv_ins

            adapted_request, _ = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )
            chunks = self._run_chat_stream(adapted_request, req)

        return [c for c in self._parse_chunks(chunks) if "sglext" in c]

    def test_streaming_output_ids_incremental_ignores_abort_chunk(self):
        # Abort re-sends the last token; it must not be appended again.
        sglext_chunks = self._run_output_ids_stream_with_graceful_abort(
            normal_chunks=[[5, 6], [7]],
            abort_output_ids=[7],
            incremental=True,
            abort_completion_tokens=3,
        )

        self.assertEqual(len(sglext_chunks), 1)
        self.assertEqual(sglext_chunks[0]["sglext"]["output_ids"], [[5, 6, 7]])

    def test_streaming_output_ids_incremental_keeps_coalesced_abort_deltas(self):
        # Coalesced abort chunk: keep real deltas, drop the repeated last token.
        sglext_chunks = self._run_output_ids_stream_with_graceful_abort(
            normal_chunks=[[5, 6]],
            abort_output_ids=[7, 8, 8],
            incremental=True,
            abort_completion_tokens=4,
        )

        self.assertEqual(len(sglext_chunks), 1)
        self.assertEqual(sglext_chunks[0]["sglext"]["output_ids"], [[5, 6, 7, 8]])

    def test_streaming_output_ids_non_incremental_abort_supersedes_earlier(self):
        sglext_chunks = self._run_output_ids_stream_with_graceful_abort(
            normal_chunks=[[5, 6]],
            abort_output_ids=[5, 6, 7],
            incremental=False,
            abort_completion_tokens=3,
        )

        self.assertEqual(len(sglext_chunks), 1)
        self.assertEqual(sglext_chunks[0]["sglext"]["output_ids"], [[5, 6, 7]])

    def test_streaming_parallel_sampling_orders_spec_details_by_choice(self):
        async def mock_generate():
            for index in (1, 0):
                yield _spec_result(index)

        self.tm.generate_request.return_value = mock_generate()
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            max_tokens=100,
            n=2,
            stream=True,
            return_spec_tokens_details=True,
        )

        parsed = self._parse_chunks(self._run_chat_stream(Mock(), req))
        details = next(chunk["sglext"] for chunk in parsed if "sglext" in chunk)[
            "spec_tokens_details"
        ]
        self.assertEqual([item["spec_cap_length"] for item in details], [1.0, 2.0])
        self.assertEqual(
            [item["spec_cap_lens_histogram"] for item in details],
            [[0, 1], [1, 1]],
        )

    def _collect_continuous_usage(self, cached_tokens):
        content = {
            "text": "Hello",
            "meta_info": {
                "id": "chatcmpl-cont-usage",
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "cached_tokens": cached_tokens,
                "finish_reason": {"type": "stop", "matched": None},
                "output_token_logprobs": None,
                "output_top_logprobs": None,
            },
            "index": 0,
        }
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            stream=True,
        )

        async def _collect():
            chunks = []
            async for chunk in self.chat._generate_stream_content(
                content=content,
                index=0,
                request=req,
                created=123,
                stream_offsets={},
                reasoning_parser_dict={},
                parser_dict={},
                has_tool_calls={},
                choice_logprobs=None,
                finish_reason_type="stop",
                continuous_usage_stats=True,
                prompt_tokens={0: 10},
                reasoning_tokens={0: 0},
                completion_tokens={0: 2},
            ):
                chunks.append(chunk)
            return chunks

        chunks = get_or_create_event_loop().run_until_complete(_collect())
        return [c["usage"] for c in self._parse_chunks(chunks) if c.get("usage")]

    def test_continuous_usage_reports_cached_tokens(self):
        """continuous_usage_stats chunks include cached tokens when cache reporting is on."""
        enter_override(
            self, get_context().override_server_args(enable_cache_report=True)
        )
        for cached_tokens in (0, 6):
            with self.subTest(cached_tokens=cached_tokens):
                usages = self._collect_continuous_usage(cached_tokens=cached_tokens)
                self.assertTrue(usages, "continuous_usage_stats attached no usage")
                self.assertEqual(
                    usages[0]["prompt_tokens_details"]["cached_tokens"],
                    cached_tokens,
                )

    def test_continuous_usage_omits_cached_tokens_when_report_disabled(self):
        """With cache reporting off, continuous_usage_stats must not leak cached tokens."""
        enter_override(
            self, get_context().override_server_args(enable_cache_report=False)
        )
        usages = self._collect_continuous_usage(cached_tokens=6)
        self.assertTrue(usages, "continuous_usage_stats attached no usage")
        self.assertIsNone(usages[0].get("prompt_tokens_details"))

    # ------------- incremental streaming output tests -------------
    def test_incremental_streaming_output_delta(self):
        """Test that streaming with incremental_streaming_output produces correct deltas.

        When incremental_streaming_output is enabled, content["text"] is already the
        incremental delta (not the full accumulated text). The delta computation must
        use content["text"] directly instead of slicing by the accumulated buffer length.

        Regression test for https://github.com/sgl-project/sglang/issues/22510.
        """
        # Enable incremental_streaming_output on the mock
        enter_override(
            self, get_context().override_server_args(incremental_streaming_output=True)
        )

        # Simulate incremental streaming: each yield has ONLY the new text (delta),
        # NOT the full accumulated text.
        incremental_chunks = [
            ("I am", None),
            (" a large", None),
            (" language model", None),
            (".", {"type": "stop", "matched": None}),
        ]

        async def _mock_generate_incremental():
            for text, finish_reason in incremental_chunks:
                yield {
                    "text": text,
                    "meta_info": {
                        "id": "chatcmpl-incr-test",
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "cached_tokens": 0,
                        "finish_reason": finish_reason,
                        "output_token_logprobs": None,
                        "output_top_logprobs": None,
                    },
                    "index": 0,
                }

        self.tm.generate_request.return_value = _mock_generate_incremental()

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            temperature=0.7,
            max_tokens=100,
            stream=True,
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            conv_ins = Mock()
            conv_ins.get_prompt.return_value = "Test prompt"
            conv_mock.return_value = conv_ins

            adapted_request, _ = self.chat._convert_to_internal_request(
                req, self.fastapi_request
            )

            async def run_stream():
                chunks = []
                async for chunk in self.chat._generate_chat_stream(
                    adapted_request, req, self.fastapi_request
                ):
                    chunks.append(chunk)
                return chunks

        loop = get_or_create_event_loop()
        chunks = loop.run_until_complete(run_stream())

        # Extract content deltas from SSE chunks
        deltas = []
        for c in chunks:
            if not c.startswith("data: ") or c.strip() == "data: [DONE]":
                continue
            data = json.loads(c[len("data: ") :])
            if "choices" in data and data["choices"]:
                content = data["choices"][0]["delta"].get("content")
                if content:
                    deltas.append(content)

        joined = "".join(deltas)
        self.assertEqual(
            joined,
            "I am a large language model.",
            f"Streaming deltas produced broken text: {deltas!r}",
        )

    # ------------- X-Data-Parallel-Rank header tests -------------

    def test_extract_routed_dp_rank_from_header_no_header(self):
        """Test that None is returned when no header is present."""
        self.fastapi_request.headers = {}
        result = self.chat.extract_routed_dp_rank_from_header(
            self.fastapi_request, body_routed_dp_rank=None
        )
        self.assertIsNone(result)

    def test_extract_routed_dp_rank_header_overrides_body(self):
        """Test that header value has higher priority than body."""
        self.fastapi_request.headers = {"x-data-parallel-rank": "3"}
        result = self.chat.extract_routed_dp_rank_from_header(
            self.fastapi_request, body_routed_dp_rank=1
        )
        self.assertEqual(result, 3)  # header wins

    def test_extract_routed_dp_rank_from_header_invalid(self):
        """Test that invalid header value raises HTTPException."""
        from fastapi import HTTPException

        self.fastapi_request.headers = {"x-data-parallel-rank": "abc"}
        with self.assertRaises(HTTPException) as context:
            self.chat.extract_routed_dp_rank_from_header(
                self.fastapi_request, body_routed_dp_rank=None
            )
        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("must be an integer", context.exception.detail)

    def test_hunyuan_reasoning_effort_dispatch(self):
        tm = _MockTokenizerManager()
        tm.server_args.reasoning_parser = "hunyuan"
        chat = OpenAIServingChat(tm, _MockTemplateManager())
        req = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "hi"}]
        )
        cases = [
            ("no_think", False),
            ("none", False),
            (None, False),
            ("high", True),
            ("low", True),
        ]
        for effort, expected in cases:
            with self.subTest(effort=effort):
                req.reasoning_effort = effort
                self.assertEqual(chat._get_reasoning_from_request(req), expected)

    def _setup_nemotron_super(self):
        """Drive _apply_jinja_template (chat_template_name=None) with a
        Nemotron-3 Super reasoning_config carrying effort_kwarg."""
        self.tm.server_args.reasoning_parser = "nemotron_3"
        self.chat.reasoning_parser = "nemotron_3"
        self.tm.server_args.served_model_name = (
            "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
        )
        self.template_manager.chat_template_name = None
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="enable_thinking",
            default_enabled=True,
            effort_kwarg="low_effort",
        )
        _use_chat_encoding(self.chat, None)

    def _run_jinja_with_effort(self, effort):
        req = ChatCompletionRequest(
            model="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort=effort,
        )
        with (
            patch.object(self.chat, "_encode_messages", return_value=None),
            patch.object(
                self.chat,
                "_handle_last_assistant_message",
                return_value=([{"role": "user", "content": "hi"}], None),
            ),
        ):
            self.chat._process_messages(req, False)
        _, kwargs = self.tm.tokenizer.apply_chat_template.call_args
        return kwargs

    def test_nemotron_super_low_effort_mapped_to_kwarg(self):
        self._setup_nemotron_super()
        kwargs = self._run_jinja_with_effort("low")
        self.assertTrue(kwargs.get("low_effort"))

    def test_nemotron_super_high_effort_warns_without_kwarg(self):
        self._setup_nemotron_super()
        with self.assertLogs(
            "sglang.srt.entrypoints.openai.serving_chat", level="WARNING"
        ) as logs:
            kwargs = self._run_jinja_with_effort("high")
        self.assertNotIn("low_effort", kwargs)
        self.assertTrue(any("only 'low' reasoning effort" in m for m in logs.output))

    def test_nemotron_nano_no_effort_kwarg(self):
        # Nano template has no low_effort, so effort_kwarg stays None and no
        # warning is emitted even for non-low effort.
        self.tm.server_args.reasoning_parser = "nemotron_3"
        self.chat.reasoning_parser = "nemotron_3"
        self.template_manager.chat_template_name = None
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="enable_thinking", default_enabled=True
        )
        _use_chat_encoding(self.chat, None)
        kwargs = self._run_jinja_with_effort("high")
        self.assertNotIn("low_effort", kwargs)

    def _use_preserved_reasoning_template(self):
        template = _compile_jinja_template(
            "{% for m in messages if m.role == 'assistant' %}"
            "{% if m.reasoning_content is not string %}"
            "{{ raise_exception('Assistant thinking fields must be strings') }}"
            "{% endif %}<think>{{ m.reasoning_content }}</think>{% endfor %}"
        )
        self.tm.tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: (
            template.render(messages=messages)
        )
        self.template_manager.jinja_template_content_format = "string"
        self.template_manager.force_reasoning = True
        self.chat.reasoning_parser = self.chat.tool_call_parser = "k2_horizon"

    def _assert_empty_reasoning_replays(self, message):
        self.assertEqual(message["reasoning_content"], "")
        request = ChatCompletionRequest(
            model="x",
            messages=[*self.basic_req.messages, message, *self.basic_req.messages],
        )
        self.chat._apply_jinja_template(request, None, False)
        self.assertEqual(self.tm.tokenizer.encode.call_args.args[0], "<think></think>")

    _K2_TOOL = {
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object"}},
    }
    _K2_TOOL_TEXT = '<ifm|tool_call>{"name":"lookup","arguments":{}}</ifm|tool_call>'

    def test_empty_reasoning_response_replays(self):
        self._use_preserved_reasoning_template()
        for tool_only in (False, True):
            with self.subTest(tool_only=tool_only):
                request = ChatCompletionRequest(
                    model="x",
                    messages=self.basic_req.messages,
                    tools=[self._K2_TOOL] if tool_only else None,
                )
                ret = _spec_result(0)
                ret["text"] = "</ifm|think>" + (
                    self._K2_TOOL_TEXT if tool_only else "Hello"
                )
                response = self.chat._build_chat_response(request, [ret], created=123)
                message = response.model_dump(mode="json")["choices"][0]["message"]
                self.assertEqual(message["content"], "" if tool_only else "Hello")
                self.assertEqual(bool(message.get("tool_calls")), tool_only)
                self._assert_empty_reasoning_replays(message)

    def test_empty_stream_reasoning_each_choice(self):
        self.template_manager.force_reasoning = True
        self.chat.reasoning_parser = self.chat.tool_call_parser = "k2_horizon"
        for tool_only in (False, True):
            with self.subTest(tool_only=tool_only):
                request = ChatCompletionRequest(
                    model="x",
                    messages=self.stream_req.messages,
                    stream=True,
                    n=2,
                    tools=[self._K2_TOOL] if tool_only else None,
                )

                async def generate():
                    for text in (
                        "</ifm|thi",
                        "</ifm|think>" + (self._K2_TOOL_TEXT if tool_only else "Hello"),
                    ):
                        for index in range(request.n):
                            ret = _spec_result(index)
                            ret["text"] = text
                            if text == "</ifm|thi":
                                ret["meta_info"]["finish_reason"] = None
                            yield ret

                self.tm.generate_request.return_value = generate()
                chunks = self._parse_chunks(self._run_chat_stream(None, request))
                self.assertFalse(any("error" in chunk for chunk in chunks), chunks)
                choices = [c for chunk in chunks for c in chunk.get("choices", [])]
                for index in range(request.n):
                    with self.subTest(index=index):
                        selected = [c for c in choices if c["index"] == index]
                        self.assertTrue(selected)
                        self.assertEqual(selected[0]["delta"]["reasoning_content"], "")
                        for choice in selected:
                            self.assertIn(
                                choice["delta"].get("reasoning_content"), (None, "")
                            )
                        self.assertEqual(
                            selected[-1]["finish_reason"],
                            "tool_calls" if tool_only else "stop",
                        )
                        self.assertEqual(
                            "".join(c["delta"].get("content") or "" for c in selected),
                            "" if tool_only else "Hello",
                        )

    def test_unparsed_reasoning_remains_null(self):
        for parser, separate in ((None, True), ("k2_horizon", False)):
            with self.subTest(parser=parser, separate=separate):
                self.chat.reasoning_parser = parser
                request = self.basic_req.model_copy(
                    update={"separate_reasoning": separate}
                )
                response = self.chat._build_chat_response(
                    request, [_spec_result(0)], created=123
                )
                self.assertIsNone(response.choices[0].message.reasoning_content)

                async def generate():
                    yield _spec_result(0)

                self.tm.generate_request.return_value = generate()
                chunks = self._parse_chunks(self._run_chat_stream(None, request))
                self.assertFalse(any("error" in chunk for chunk in chunks))
                for chunk in chunks:
                    for choice in chunk.get("choices", []):
                        self.assertIsNone(choice["delta"].get("reasoning_content"))

    def test_empty_reasoning_is_null_for_non_k2_parser(self):
        """A non-K2 parser that finds no reasoning reports reasoning_content as None, not ''."""
        self.chat.reasoning_parser = "qwen3"
        self.template_manager.force_reasoning = False
        request = self.basic_req.model_copy(update={"separate_reasoning": True})
        ret = _spec_result(0)
        ret["text"] = "Hello"
        response = self.chat._build_chat_response(request, [ret], created=123)
        message = response.choices[0].message
        self.assertEqual(message.content, "Hello")
        self.assertIsNone(message.reasoning_content)

    def test_missing_reasoning_history_still_rejected(self):
        self._use_preserved_reasoning_template()
        for reasoning in ({}, {"reasoning_content": None}):
            with self.subTest(reasoning=reasoning):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[
                        *self.basic_req.messages,
                        {"role": "assistant", "content": "Hello", **reasoning},
                        *self.basic_req.messages,
                    ],
                )
                with self.assertRaisesRegex(
                    ValueError, "thinking fields must be strings"
                ):
                    self.chat._apply_jinja_template(request, None, False)

    def test_non_stream_reasoning_response_preserves_payload_whitespace(self):
        self.chat.reasoning_parser = "qwen3"
        self.template_manager.force_reasoning = False

        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            stream=False,
            separate_reasoning=True,
        )
        ret = [
            {
                "text": "<think>\nLet me think\n</think>\n\nThe answer is 42.\n",
                "meta_info": {
                    "id": "chatcmpl-test",
                    "prompt_tokens": 5,
                    "completion_tokens": 8,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop", "matched": None},
                    "weight_version": "test",
                },
                "index": 0,
            }
        ]

        response = self.chat._build_chat_response(req, ret, created=123)

        message = response.choices[0].message
        self.assertEqual(message.reasoning_content, "\nLet me think\n")
        self.assertEqual(message.content, "\n\nThe answer is 42.\n")

    # ------------- reasoning config tests -------------
    def test_get_reasoning_from_request_default_true_toggle(self):
        self.tm.server_args.reasoning_parser = "qwen3"
        self.chat.reasoning_parser = "qwen3"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="enable_thinking", default_enabled=True
        )

        enabled_by_default = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "Hi?"}]
        )
        disabled_explicitly = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            chat_template_kwargs={"enable_thinking": False},
        )

        self.assertTrue(self.chat._get_reasoning_from_request(enabled_by_default))
        self.assertFalse(self.chat._get_reasoning_from_request(disabled_explicitly))

    def test_get_reasoning_from_request_default_false_toggle(self):
        self.tm.server_args.reasoning_parser = "deepseek-v3"
        self.chat.reasoning_parser = "deepseek-v3"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=False
        )

        disabled_by_default = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "Hi?"}]
        )
        enabled_explicitly = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            chat_template_kwargs={"thinking": True},
        )

        self.assertFalse(self.chat._get_reasoning_from_request(disabled_by_default))
        self.assertTrue(self.chat._get_reasoning_from_request(enabled_explicitly))

    def test_guarded_thinking_default_streaming(self):
        self._setup_fallback("ling3")
        cases = [
            (False, None, True),
            (True, None, False),
            (False, True, True),
            (True, False, False),
        ]
        for default, override, stream_reasoning in cases:
            with self.subTest(default=default, override=override):
                template = (
                    "{%- if enable_thinking is not defined -%}"
                    "{%- set enable_thinking = " + str(default).lower() + " -%}"
                    "{%- endif -%}"
                )
                force, config = detect_reasoning_pattern(template)
                self.template_manager.force_reasoning = force
                self.template_manager.reasoning_config = config
                request = ChatCompletionRequest(
                    model="test-model",
                    messages=[{"role": "user", "content": "Hi"}],
                    stream=True,
                    stream_reasoning=stream_reasoning,
                    chat_template_kwargs=None
                    if override is None
                    else {"enable_thinking": override},
                )
                enabled = default if override is None else override
                self.assertEqual(
                    self.chat._get_reasoning_from_request(request), enabled
                )
                chunks = (["Let me think.", "</think>"] if enabled else []) + [
                    "The answer ",
                    "is 42.",
                ]
                parsers = {}
                reasoning_parts, content_parts = [], []
                for chunk in chunks + [""]:
                    reasoning, content = self.chat._process_reasoning_stream(
                        0,
                        chunk,
                        parsers,
                        {},
                        request,
                        finish_reason_type="stop" if chunk == "" else None,
                    )
                    reasoning_parts.append(reasoning or "")
                    content_parts.append(content or "")
                self.assertEqual("".join(content_parts), "The answer is 42.")
                self.assertEqual(
                    "".join(reasoning_parts), "Let me think." if enabled else ""
                )

    def _setup_mistral_reasoning(self):
        self.tm.server_args.reasoning_parser = "mistral"
        self.chat.reasoning_parser = "mistral"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            special_case="mistral"
        )

    def test_mistral_common_thinking_capability(self):
        self._setup_mistral_reasoning()
        self.chat._uses_mistral_common_tokenizer = True
        setting = self.tm.tokenizer.tokenizer.instruct_tokenizer.tokenizer.model_settings_builder.reasoning_effort
        for values, supported in [
            (None, False),
            (["none"], False),
            (["none", "high"], True),
        ]:
            with self.subTest(values=values):
                setting.values = values
                self.assertIs(self.chat.supports_mistral_common_thinking, supported)
        self.chat._uses_mistral_common_tokenizer = False
        self.assertFalse(self.chat.supports_mistral_common_thinking)

    def test_continued_open_reasoning_reaches_the_grammar(self):
        self._setup_mistral_reasoning()
        user = {"role": "user", "content": "Is [THINK] a token?"}
        cases = (
            ("[THINK]I need to check", "high", True),
            ("[THINK]a[/THINK]b[THINK]c", "high", True),
            ("[THINK]a[/THINK]{", "high", False),
            ("[THINK]I need to check", "none", False),
            (None, "high", False),
        )
        for prefix, effort, expected in cases:
            with self.subTest(prefix=prefix, effort=effort):
                fields = {
                    "messages": [user],
                    "reasoning_effort": effort,
                    "response_format": {"type": "json_object"},
                }
                if prefix is not None:
                    fields["messages"] = [
                        user,
                        {"role": "assistant", "content": prefix},
                    ]
                    fields["continue_final_message"] = True
                adapted, _ = self._convert_rendered_as("", **fields)
                self.assertIs(
                    get_request_reasoning_open(
                        adapted.sampling_params.get("custom_params")
                    ),
                    expected,
                )

    def test_continued_content_parts_follow_the_rendered_prefix(self):
        self._setup_mistral_reasoning()
        self.template_manager.chat_template_name = None
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        cases = (
            ("string", "Prefix", "[THINK]new[/THINK]answer", ("new", "answer"), False),
            (
                "string",
                "[THINK]checking",
                " more[/THINK]answer",
                (" more", "answer"),
                True,
            ),
            (
                "openai",
                "[THINK]checking",
                "[THINK]new[/THINK]answer",
                ("new", "answer"),
                False,
            ),
        )
        for content_format, text, output, expected, reasoning_open in cases:
            self.template_manager.jinja_template_content_format = content_format
            fields = {
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": [{"type": "text", "text": text}]},
                ],
                "continue_final_message": True,
                "reasoning_effort": "high",
                "separate_reasoning": True,
            }
            with self.subTest(content_format=content_format, text=text):
                adapted, _ = self._convert_rendered_as("", **fields)
                self.assertIs(
                    get_request_reasoning_open(
                        adapted.sampling_params.get("custom_params")
                    ),
                    reasoning_open,
                )
                for stream in (False, True):
                    self.assertEqual(
                        self._served(
                            self._stopped_on_token(output, 2), stream, **fields
                        ),
                        (*expected, []),
                    )

    # --- fallback path tests (config=None, uses reasoning_default) ---

    def test_get_reasoning_from_request_special_cases(self):
        self.tm.server_args.reasoning_parser = "mistral"
        self.chat.reasoning_parser = "mistral"
        req = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "Hi?"}]
        )

        self.template_manager.reasoning_config = ReasoningToggleConfig(
            special_case="always"
        )
        self.assertTrue(self.chat._get_reasoning_from_request(req))

        self.template_manager.reasoning_config = ReasoningToggleConfig(
            special_case="mistral"
        )
        self.assertFalse(self.chat._get_reasoning_from_request(req))
        req.reasoning_effort = "medium"
        self.assertTrue(self.chat._get_reasoning_from_request(req))

    def _setup_fallback(self, parser_name):
        """Set up reasoning with config=None to exercise the fallback path."""
        self.tm.server_args.reasoning_parser = parser_name
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        self.chat.reasoning_parser = parser_name
        self.template_manager.reasoning_config = None

    def test_fallback_always_mode(self):
        self._setup_fallback("deepseek-r1")
        req = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "Hi?"}]
        )
        self.assertTrue(self.chat._get_reasoning_from_request(req))

    def test_fallback_mistral_mode(self):
        self._setup_fallback("mistral")
        req_no_effort = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "Hi?"}]
        )
        self.assertFalse(self.chat._get_reasoning_from_request(req_no_effort))

        req_with_effort = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            reasoning_effort="high",
        )
        self.assertTrue(self.chat._get_reasoning_from_request(req_with_effort))

    def test_fallback_enable_thinking_mode_default_on(self):
        self._setup_fallback("qwen3")
        req_default = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "Hi?"}]
        )
        self.assertTrue(self.chat._get_reasoning_from_request(req_default))

        req_disabled = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            chat_template_kwargs={"enable_thinking": False},
        )
        self.assertFalse(self.chat._get_reasoning_from_request(req_disabled))

    def test_fallback_explicit_thinking_mode_default_off(self):
        self._setup_fallback("deepseek-v3")
        req_default = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "Hi?"}]
        )
        self.assertFalse(self.chat._get_reasoning_from_request(req_default))

        req_enabled = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            chat_template_kwargs={"thinking": True},
        )
        self.assertTrue(self.chat._get_reasoning_from_request(req_enabled))

    def test_fallback_explicit_enable_thinking_mode_default_off(self):
        self._setup_fallback("mimo")
        req_default = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "Hi?"}]
        )
        self.assertFalse(self.chat._get_reasoning_from_request(req_default))

        req_enabled = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi?"}],
            chat_template_kwargs={"enable_thinking": True},
        )
        self.assertTrue(self.chat._get_reasoning_from_request(req_enabled))

    def test_fallback_ling3_default_on(self):
        """Ling3 public checkpoints default `thinking_option='on'` in the chat
        template when `enable_thinking` is omitted, and the template detector
        cannot infer that indirect assignment. The parser fallback must mirror
        the template default: omitted kwargs enable reasoning, only an explicit
        `enable_thinking=False` disables it. Regression: the detector shipped
        with `explicit_enable_thinking`, which left `reasoning_content` null on
        default requests while the model was in fact thinking."""
        self._setup_fallback("ling3")
        req = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "hi"}]
        )
        cases = [
            (None, True),  # no chat_template_kwargs → thinking (template default)
            ({}, True),  # empty kwargs → thinking
            ({"enable_thinking": True}, True),  # explicit on
            ({"enable_thinking": False}, False),  # explicit off
        ]
        for kwargs, expected in cases:
            with self.subTest(kwargs=kwargs):
                req.chat_template_kwargs = kwargs
                self.assertEqual(self.chat._get_reasoning_from_request(req), expected)

    def test_fallback_no_detector_returns_false(self):
        self.chat.reasoning_parser = "qwen3"
        self.chat._reasoning_detector = None
        self.template_manager.reasoning_config = None
        req = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "Hi?"}]
        )
        self.assertFalse(self.chat._get_reasoning_from_request(req))

    # --- poolside_v1 (Laguna-XS.2) regression tests ---

    def test_qwen4_serving_contracts(self):
        sa = ServerArgs(model_path="dummy", trust_request_chat_template=True)
        sa.default_chat_template_kwargs = {"reasoning_effort": "low"}
        reset_context(), publish(sa, role="tokenizer")
        tm, tpl, act = self.tm, self.template_manager, Mock(return_value=[1, 3])
        tm.server_args.tool_call_parser = tm.server_args.reasoning_parser = "qwen4"
        tids = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}
        ns = {"chat_template": None, "bos_token_id": None, "apply_chat_template": act}
        ns["convert_tokens_to_ids"] = lambda _, t: tids.get(t)
        tm.tokenizer, tpl.chat_template_name = type("Qwen4Tokenizer", (), ns)(), None
        chat, msg = OpenAIServingChat(tm, tpl), [{"role": "user", "content": "hi"}]
        nat, tpl.chat_template_name = chat.supports_native_reasoning_history(), "chatml"
        named, tpl.chat_template_name = chat.supports_native_reasoning_history(), None
        for b in (True, False):
            kw = {"enable_thinking": b, "reasoning_effort": "off" if b else "high"}
            r = ChatCompletionRequest(model="m", messages=msg, chat_template_kwargs=kw)
            self.assertRaises(ValueError, chat._convert_to_internal_request, r)
        p = {"model": "m", "messages": msg, "reasoning_effort": "none"}
        p["chat_template_kwargs"] = {"enable_thinking": True}
        chat._convert_to_internal_request(ChatCompletionRequest.model_validate(p))
        p["chat_template_kwargs"] = {"chat_template": "x"}
        err = chat._validate_request(ChatCompletionRequest.model_validate(p))
        ts = [Tool(type="function", function=Function(name="f", parameters={}))]
        cut = "<tool_call>\n<function=f>\n<parameter=a>\nx"
        q, call = cut + "</think>ok", cut + "\n</parameter>\n</function>\n</tool_call>"
        out, c = [], [1, 3, 4]
        cs = ((q, 2, [1, 3], None), (call, 2, c, None))
        for t, mid, pids, st in (*cs, (cut, 9, c, [9]), (cut, 2, c, [9])):
            rq = ChatCompletionRequest(model="m", messages=msg, tools=ts)
            rq.separate_reasoning, rq.input_ids, rq.stop_token_ids = False, pids, st
            m = {"id": "r", "prompt_tokens": 1, "completion_tokens": 1}
            m.update(finish_reason={"type": "stop", "matched": mid}, weight_version="0")
            out.append(chat._build_chat_response(rq, [{"text": t, "meta_info": m}], 0))
        mm = MessageProcessingResult("", [1], ["x"], None, None, [], [])
        got = (nat, named, act.call_args.kwargs["reasoning_effort"], "Qwen4" in err)
        got += (out[0].choices[0].message.content, out[1].choices[0].finish_reason)
        got += (out[2].choices[0].finish_reason, out[3].status_code)
        self.assertEqual(chat._engine_prompt(mm, True), ("input_ids", [1]))
        self.assertEqual(got, (True, False, "low", True, q, "tool_calls", "stop", 500))

    def test_build_chat_response_qwen3_thinking_forces_reasoning(self):
        self.tm.server_args.reasoning_parser = "qwen3-thinking"
        self.chat.reasoning_parser = "qwen3-thinking"
        self.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="enable_thinking", default_enabled=True
        )

        req = ChatCompletionRequest(
            model="Qwen/Qwen3-0.6B",
            messages=[{"role": "user", "content": "Hi?"}],
            separate_reasoning=True,
            chat_template_kwargs={"enable_thinking": False},
        )
        ret_item = {
            "text": "42",
            "meta_info": {
                "id": f"chatcmpl-{uuid.uuid4()}",
                "prompt_tokens": 10,
                "completion_tokens": 1,
                "weight_version": "default",
                "finish_reason": {"type": "stop", "matched": None},
            },
            "index": 0,
        }

        response = self.chat._build_chat_response(req, [ret_item], created=0)
        msg = response.choices[0].message
        self.assertEqual(msg.content, "")
        self.assertEqual(msg.reasoning_content, "42")

    def test_poolside_v1_enable_thinking_dispatch(self):
        """Laguna chat template defaults `enable_thinking=false`. Parser must
        follow that default — must NOT return True via the generic fallback.
        After the reasoning-config refactor, this is driven by
        `_PoolsideV1Detector.reasoning_default = "explicit_enable_thinking"`."""
        self._setup_fallback("poolside_v1")
        req = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "hi"}]
        )
        cases = [
            (None, False),  # no chat_template_kwargs → non-thinking (default)
            ({}, False),  # empty kwargs → non-thinking
            ({"enable_thinking": False}, False),  # explicit off
            ({"enable_thinking": True}, True),  # explicit on
        ]
        for kwargs, expected in cases:
            with self.subTest(kwargs=kwargs):
                req.chat_template_kwargs = kwargs
                self.assertEqual(self.chat._get_reasoning_from_request(req), expected)

    def test_poolside_v1_does_not_double_prepend_think(self):
        """When `enable_thinking=True` for poolside_v1, the HF chat template
        already emits `<think>` via add_generation_prompt — server must NOT
        append a second `<think>`. After the refactor this is guarded by
        `_PoolsideV1Detector.thinks_internally = True` (inherited from Qwen3Detector).
        """
        self._setup_fallback("poolside_v1")
        req = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs={"enable_thinking": True},
        )
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.generate_chat_conv"
        ) as conv_mock:
            conv_ins = Mock(enable_thinking_suffix=None)
            conv_ins.get_prompt.return_value = "BASE_PROMPT"
            conv_ins.image_data = conv_ins.audio_data = conv_ins.video_data = None
            conv_ins.modalities = []
            conv_ins.stop_str = []
            conv_mock.return_value = conv_ins
            result = self.chat._apply_conversation_template(req, is_multimodal=False)
        self.assertEqual(result.prompt, "BASE_PROMPT")

    def test_encode_messages_returns_none_by_default(self):
        """Default _encode_messages returns None (use standard encoding)."""
        result = self.chat._encode_messages([], Mock(), False, image_data=[])
        self.assertIsNone(result)


class TestAllowedToolsServing(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        self.enterContext(patch_passthrough_walle_if_uninstalled())
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.tm = _MockTokenizerManager()
        self.tm.server_args.tool_call_parser = "kimi_k3"
        self.tm.model_config.get_default_sampling_params.return_value = {}
        self.tm.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        self.template_manager = _MockTemplateManager()
        self.template_manager.chat_template_name = None
        self.chat = _make_k3_test_chat(self.tm, self.template_manager)
        self.raw_request = Request({"type": "http", "headers": []})
        self.internal_request = None

    def _request(self, mode="auto", names=("A", "B"), **kwargs):
        return ChatCompletionRequest(
            messages=[{"role": "user", "content": "Choose a tool."}],
            tools=[
                {
                    "type": "function",
                    "function": {"name": name, "parameters": {"type": "object"}},
                }
                for name in ("A", "B", "C")
            ],
            tool_choice={
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": mode,
                    "tools": [
                        {"type": "function", "function": {"name": name}}
                        for name in names
                    ],
                },
            },
            **kwargs,
        )

    def _complete(self, request, text="No tool needed.", *, finish_type="stop"):
        self.internal_request = None

        async def generate(internal_request, raw_request):
            self.internal_request = internal_request
            chunks = range(1, len(text) + 1) if request.stream else [len(text)]
            for end in chunks:
                results = [_spec_result(index) for index in range(request.n)]
                for result in results:
                    result["text"] = text[:end]
                    result["meta_info"]["finish_reason"] = (
                        {"type": finish_type} if end == len(text) else None
                    )
                    if request.stream:
                        yield result
                if not request.stream:
                    yield results

        async def complete():
            self.tm.generate_request = generate
            response = await self.chat.handle_request(request, self.raw_request)
            if isinstance(response, StreamingResponse):
                return [
                    json.loads(chunk.removeprefix("data: "))
                    async for chunk in response.body_iterator
                    if chunk.startswith("data: ") and "[DONE]" not in chunk
                ]
            return response

        return run_on_tool_schema_loop(complete())

    def test_allowed_subset_keeps_all_declarations_and_installs_constraint(self):
        for names in (("A", "B"), ("B",), ()):
            with self.subTest(names=names):
                response = self._complete(self._request(names=names))
                self.assertEqual(response.choices[0].message.content, "No tool needed.")
                self.assertIsNone(response.choices[0].message.tool_calls)
                rendered_tools = self.tm.tokenizer.apply_chat_template.call_args.kwargs[
                    "tools"
                ]
                self.assertEqual(
                    [tool["function"]["name"] for tool in rendered_tools],
                    ["A", "B", "C"],
                )
                self.assertNotIn("strict", rendered_tools[0]["function"])
                self.assertTrue(self.internal_request.sampling_params["structural_tag"])

    def test_allowed_tools_k3_template_hints_preserve_choice_and_grammar(self):
        """Required/empty allowlists need matching tool-use hints;
        otherwise K3 can emit XML or malformed tool markers as plain text.
        """
        call = (
            TOOLS_OPEN
            + '<|open|>call tool="B" index="1"<|sep|><|close|>call<|sep|>'
            + TOOLS_CLOSE
        )
        fields = {"tool_choice", "tools", "chat_template_kwargs"}
        for mode, names, template_choice in (
            ("auto", (), "none"),
            ("required", (), "none"),
            ("auto", ("B",), None),
            ("required", ("B",), "required"),
            ("auto", ("A", "B"), None),
            ("required", ("A", "B"), "required"),
        ):
            for stream in (False, True):
                for template_kwargs, expected_hint in (
                    ({"thinking": False}, template_choice),
                    ({"thinking": False, "tool_choice": "auto"}, "auto"),
                ):
                    with self.subTest(
                        mode=mode, stream=stream, names=names, kwargs=template_kwargs
                    ):
                        request = self._request(
                            mode=mode,
                            names=names,
                            stream=stream,
                            chat_template_kwargs=template_kwargs,
                        )
                        original_choice = request.tool_choice
                        original_fields = request.model_dump(include=fields)
                        original_tools = [
                            tool.model_dump(exclude_unset=True)
                            for tool in request.tools
                        ]
                        prefix = RESPONSE_CLOSE if mode == "required" and names else ""
                        text = prefix + call if names else "No tool needed."
                        result = self._complete(request, text)
                        if stream:
                            self.assertFalse(any("error" in event for event in result))
                        else:
                            self.assertIsInstance(result, ChatCompletionResponse)
                        rendered = self.tm.tokenizer.apply_chat_template.call_args
                        self.assertEqual(
                            rendered.kwargs.get("tool_choice"), expected_hint
                        )
                        self.assertEqual(rendered.kwargs["tools"], original_tools)
                        self.assertIs(request.tool_choice, original_choice)
                        self.assertEqual(
                            request.model_dump(include=fields), original_fields
                        )
                        grammar = xgr.Grammar.from_structural_tag(
                            self.internal_request.sampling_params["structural_tag"]
                        )
                        self.assertTrue(_is_grammar_accept_string(grammar, text))
                        if prefix:
                            self.assertFalse(_is_grammar_accept_string(grammar, call))
                        self.assertFalse(
                            _is_grammar_accept_string(
                                grammar, prefix + call.replace('tool="B"', 'tool="C"')
                            )
                        )

    def test_auto_stream_can_reply_without_calls_even_with_an_empty_allowlist(self):
        for names in (("A",), ()):
            with self.subTest(names=names):
                response = self._complete(self._request(names=names, stream=True))
                deltas = [
                    choice["delta"]
                    for event in response
                    for choice in event.get("choices", [])
                ]
                self.assertEqual(
                    "".join(delta.get("content") or "" for delta in deltas),
                    "No tool needed.",
                )
                self.assertFalse(any(delta.get("tool_calls") for delta in deltas))
                self.assertFalse(any("error" in event for event in response))

    def test_native_calls_work_with_streaming_reasoning_and_text_response_format(self):
        self.tm.server_args.reasoning_parser = "kimi_k3"
        self.chat = _make_k3_test_chat(self.tm, self.template_manager)
        calls = (
            TOOLS_OPEN
            + '<|open|>call tool="B" index="1"<|sep|><|close|>call<|sep|>'
            + TOOLS_CLOSE
        )
        for stream in (False, True):
            for mode in ("auto", "required"):
                for thinking in (False, True):
                    with self.subTest(stream=stream, mode=mode, thinking=thinking):
                        response = self._complete(
                            self._request(
                                mode=mode,
                                stream=stream,
                                chat_template_kwargs={"thinking": thinking},
                                response_format={"type": "text"},
                            ),
                            ("Thinking." + THINK_CLOSE if thinking else "") + calls,
                        )
                        if stream:
                            messages = [
                                choice["delta"]
                                for event in response
                                for choice in event.get("choices", [])
                            ]
                            deltas = [
                                call
                                for message in messages
                                for call in message.get("tool_calls", [])
                            ]
                            names = [
                                call["function"]["name"]
                                for call in deltas
                                if "id" in call
                            ]
                            self.assertEqual(
                                "".join(
                                    call["function"]["arguments"] for call in deltas
                                ),
                                "{}",
                            )
                            reasoning = "".join(
                                message.get("reasoning_content") or ""
                                for message in messages
                            )
                            self.assertFalse(
                                any("error" in event for event in response)
                            )
                        else:
                            message = response.choices[0].message
                            names = [call.function.name for call in message.tool_calls]
                            reasoning = message.reasoning_content or ""
                        self.assertEqual(names, ["B"])
                        self.assertEqual(reasoning, "Thinking." if thinking else "")
                        self.assertEqual(
                            self.internal_request.require_reasoning, thinking
                        )

    def test_non_strict_response_schema_is_not_an_active_constraint(self):
        response = self._complete(
            self._request(
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "schema": {"type": "object"},
                        "strict": False,
                    },
                }
            )
        )
        self.assertIsNone(response.choices[0].message.tool_calls)
        self.assertNotIn("json_schema", self.internal_request.sampling_params)
        self.assertTrue(self.internal_request.sampling_params["structural_tag"])

    def test_message_declarations_remain_in_place_and_all_schemas_are_validated(self):
        # Exercise the generic template and Python schema normalization.
        _use_chat_encoding(self.chat, None)
        self.enterContext(envs.SGLANG_ENABLE_KIMI_K3_WALLE.override(False))
        request = self._request(names=("B",))
        request.tools[2].function.parameters = {
            "type": "object",
            "properties": {"n": {"type": "int"}},
        }
        request = ChatCompletionRequest.model_validate(
            {
                **request.model_dump(),
                "tools": [request.tools[0].model_dump(exclude_unset=True)],
                "messages": [
                    {
                        "role": "system",
                        "content": "",
                        "tools": [
                            tool.model_dump(exclude_unset=True)
                            for tool in request.tools[1:]
                        ],
                    },
                    {"role": "user", "content": "Hello"},
                ],
            }
        )
        self._complete(request)
        rendered = self.tm.tokenizer.apply_chat_template.call_args
        self.assertEqual(
            [t["function"]["name"] for t in rendered.kwargs["tools"]], ["A"]
        )
        message_tools = rendered.args[0][0]["tools"]
        self.assertEqual([t["function"]["name"] for t in message_tools], ["B", "C"])
        self.assertEqual(
            message_tools[1]["function"]["parameters"]["properties"]["n"]["type"],
            "integer",
        )
        request.messages[0].tools[1].function.parameters = {"type": "invalid_type"}
        with self.assertRaises(SchemaError) as original_error:
            Draft202012Validator.check_schema(
                request.messages[0].tools[1].function.parameters
            )
        response = self._complete(request)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            json.loads(response.body)["message"],
            "Tool 2 function has invalid 'parameters' schema: "
            + str(original_error.exception),
        )
        self.assertIsNone(self.internal_request)

    @unittest.skipUnless(walle_installed(), "walle is not installed")
    def test_walle_rejects_non_object_parameters_before_grammar_fallback(self):
        for mode, stream in itertools.product(("auto", "required"), (False, True)):
            with self.subTest(mode=mode, stream=stream):
                request = self._request(mode=mode, stream=stream)
                request.tools[0].function.strict = True
                request.tools[0].function.parameters = {"type": "array"}
                response = self._complete(request)
                self.assertEqual(response.status_code, 400)
                self.assertIn(
                    'parameters.type must be "object"',
                    json.loads(response.body)["error"]["message"],
                )
                self.assertIsNone(self.internal_request)

    @envs.SGLANG_ENABLE_KIMI_K3_WALLE.override(False)
    def test_constraint_construction_failure_uses_existing_fallback(self):
        for mode in ("auto", "required"):
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    request = self._request(mode=mode, stream=stream)
                    request.tools[0].function.strict = True
                    request.tools[0].function.parameters = {"type": "array"}
                    response = self._complete(request)
                    if stream:
                        self.assertFalse(any("error" in event for event in response))
                    else:
                        self.assertIsInstance(response, ChatCompletionResponse)
                        self.assertEqual(
                            response.choices[0].message.content, "No tool needed."
                        )
                    self.assertIsNotNone(self.internal_request)
                    self.assertIsNone(
                        self.internal_request.sampling_params.get("structural_tag")
                    )
                    self.assertIsNone(
                        self.internal_request.sampling_params.get("json_schema")
                    )

    def test_empty_allowlist_without_declarations_still_constrains_generation(self):
        for mode, tools in (
            ("auto", None),
            ("auto", []),
            ("required", None),
            ("required", []),
        ):
            for stream in (False, True):
                with self.subTest(mode=mode, tools=tools, stream=stream):
                    request = self._request(mode=mode, names=(), stream=stream)
                    request.tools = tools
                    response = self._complete(request)
                    if stream:
                        self.assertFalse(any("error" in event for event in response))
                        deltas = [
                            choice["delta"]
                            for event in response
                            for choice in event.get("choices", [])
                        ]
                        text = "".join(delta.get("content") or "" for delta in deltas)
                        self.assertFalse(
                            any(delta.get("tool_calls") for delta in deltas)
                        )
                    else:
                        text = response.choices[0].message.content
                        self.assertIsNone(response.choices[0].message.tool_calls)
                    self.assertEqual(text, "No tool needed.")
                    grammar = xgr.Grammar.from_structural_tag(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                    self.assertTrue(_is_grammar_accept_string(grammar, text))
                    self.assertFalse(
                        _is_grammar_accept_string(
                            grammar,
                            TOOLS_OPEN
                            + '<|open|>call tool="A" index="1"<|sep|><|close|>call<|sep|>'
                            + TOOLS_CLOSE,
                        )
                    )

    def test_output_constraints_conflict_with_both_allowed_tools_modes(self):
        constraints = [
            {"response_format": {"type": "json_object"}},
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "schema": {"type": "object"}},
                }
            },
            {
                "response_format": {
                    "type": "structural_tag",
                    "format": {"type": "any_text"},
                }
            },
            {"regex": "[a-z]+"},
            {"ebnf": 'root ::= "answer"'},
        ]
        for stream in (False, True):
            for mode in ("auto", "required"):
                for constraint in constraints:
                    with self.subTest(stream=stream, mode=mode, constraint=constraint):
                        response = self._complete(
                            self._request(mode=mode, stream=stream, **constraint)
                        )
                        self.assertEqual(response.status_code, 400)
                        self.assertIn(
                            "cannot be combined",
                            json.loads(response.body)["error"]["message"],
                        )
                        self.assertIsNone(self.internal_request)

    def test_invalid_allowlist_is_rejected_before_generation(self):
        for stream in (False, True):
            for has_declarations in (False, True):
                for mode, names in (
                    ("auto", ("A", "missing")),
                    ("required", ("A", "missing")),
                ):
                    with self.subTest(
                        stream=stream,
                        has_declarations=has_declarations,
                        mode=mode,
                        names=names,
                    ):
                        request = self._request(mode=mode, names=names, stream=stream)
                        if not has_declarations:
                            request.tools = None
                        response = self._complete(request)
                        self.assertEqual(response.status_code, 400)
                        self.assertIn(
                            "allowed_tools",
                            json.loads(response.body)["error"]["message"],
                        )
                        self.assertIsNone(self.internal_request)

    def test_allowed_tools_preserves_existing_output_parsing(self):
        """Grammar selection must not add rejection to the native parser's output."""
        text = (
            TOOLS_OPEN + '<|open|>call tool="A" index="1"<|sep|>'
            '<|open|>argument key="body" type="string"<|sep|>'
            "<|close|>call<|sep|>"
            '<|open|>call tool="C" index="2"<|sep|><|close|>call<|sep|>'
            "<|close|>argument<|sep|><|close|>call<|sep|>" + TOOLS_CLOSE
        )
        for mode in ("auto", "required"):
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    outputs = []
                    for allowed in (False, True):
                        request = self._request(mode=mode, stream=stream)
                        if not allowed:
                            request.tool_choice = mode
                        response = self._complete(request, text)
                        if stream:
                            self.assertFalse(
                                any("error" in event for event in response)
                            )
                            outputs.append(
                                [
                                    call["function"]
                                    for event in response
                                    for choice in event.get("choices", [])
                                    for call in choice.get("delta", {}).get(
                                        "tool_calls", []
                                    )
                                ]
                            )
                        else:
                            self.assertIsInstance(response, ChatCompletionResponse)
                            outputs.append(
                                [
                                    call.function.model_dump()
                                    for call in response.choices[0].message.tool_calls
                                    or []
                                ]
                            )
                    self.assertEqual(outputs[0], outputs[1])
                    grammar = xgr.Grammar.from_structural_tag(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                    self.assertTrue(_is_grammar_accept_string(grammar, text))

    def test_parallel_limit_is_per_choice_and_preserves_legal_calls(self):
        for stream in (False, True):
            for parallel in (False, True):
                with self.subTest(stream=stream, parallel=parallel):
                    names = ["A", "B"] if parallel else ["B"]
                    text = (
                        TOOLS_OPEN
                        + "".join(
                            f'<|open|>call tool="{name}" index="1"<|sep|>'
                            "<|close|>call<|sep|>"
                            for name in names
                        )
                        + TOOLS_CLOSE
                    )
                    response = self._complete(
                        self._request(stream=stream, n=2, parallel_tool_calls=parallel),
                        text,
                    )
                    if stream:
                        self.assertFalse(any("error" in event for event in response))
                        calls_by_choice = {0: [], 1: []}
                        for event in response:
                            for choice in event.get("choices", []):
                                for call in choice["delta"].get("tool_calls", []):
                                    opened = calls_by_choice[choice["index"]]
                                    if "id" in call:
                                        self.assertEqual(call["index"], len(opened))
                                        opened.append(call["function"]["name"])
                                    else:
                                        self.assertLess(call["index"], len(opened))
                                        self.assertEqual(
                                            set(call["function"]), {"arguments"}
                                        )
                    else:
                        calls_by_choice = {
                            choice.index: [
                                call.function.name for call in choice.message.tool_calls
                            ]
                            for choice in response.choices
                        }
                    self.assertEqual(calls_by_choice, {0: names, 1: names})

    def test_required_preserves_incomplete_output_on_both_pd_workers(self):
        """Incomplete PD output must retain its finish reason on both workers."""
        for mode in ("prefill", "decode"):
            publish(
                ServerArgs(model_path="dummy", disaggregation_mode=mode),
                role="tokenizer",
            )
            self.chat = _make_k3_test_chat(self.tm, self.template_manager)
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    response = self._complete(
                        self._request(
                            mode="required",
                            stream=stream,
                            max_completion_tokens=512,
                            bootstrap_host="127.0.0.1",
                            bootstrap_room=1,
                        ),
                        "<|open|>",
                        finish_type="length",
                    )
                    self.assertTrue(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                    if stream:
                        self.assertFalse(any("error" in event for event in response))
                        finishes = [
                            choice["finish_reason"]
                            for event in response
                            for choice in event.get("choices", [])
                            if choice.get("finish_reason") is not None
                        ]
                        self.assertEqual(finishes, ["length"])
                    else:
                        self.assertIsInstance(response, ChatCompletionResponse)
                        self.assertEqual(response.choices[0].finish_reason, "length")
                        self.assertIsNone(response.choices[0].message.tool_calls)

    def test_required_preserves_length_truncation_before_a_call(self):
        """A truncated grammar-valid prefix must not become a validation error."""
        header = TOOLS_OPEN + '<|open|>call tool="B" index="1"<|sep|>'
        for stream, prefix in (
            (False, header),
            (True, header.removesuffix("<|sep|>")),
            (True, header),
        ):
            with self.subTest(stream=stream, prefix=prefix):
                response = self._complete(
                    self._request(mode="required", stream=stream),
                    prefix,
                    finish_type="length",
                )
                compiler = xgr.GrammarCompiler(
                    xgr.TokenizerInfo([bytes([i]) for i in range(256)])
                )
                matcher = xgr.GrammarMatcher(
                    compiler.compile_structural_tag(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                )
                self.assertTrue(matcher.accept_string(prefix))
                self.assertFalse(matcher.is_completed())
                if stream:
                    self.assertFalse(any("error" in event for event in response))
                    choices = [
                        choice
                        for event in response
                        for choice in event.get("choices", [])
                    ]
                    self.assertEqual(choices[-1]["finish_reason"], "length")
                    calls = [
                        call
                        for choice in choices
                        for call in choice["delta"].get("tool_calls", [])
                    ]
                    if prefix == header:
                        # The complete header opens a slot, but cannot synthesize a closing brace.
                        self.assertEqual(
                            [call["function"] for call in calls],
                            [{"name": "B", "arguments": ""}, {"arguments": "{"}],
                        )
                    else:
                        self.assertEqual(calls, [])
                else:
                    self.assertIsInstance(response, ChatCompletionResponse)
                    self.assertEqual(response.choices[0].finish_reason, "length")
                    self.assertIsNone(response.choices[0].message.tool_calls)

    def test_k3_parser_installs_grammar_without_native_encoder(self):
        """A generic chat template must not disable the selected K3 tool grammar."""
        _use_chat_encoding(self.chat, None)
        call = (
            TOOLS_OPEN
            + '<|open|>call tool="B" index="1"<|sep|><|close|>call<|sep|>'
            + TOOLS_CLOSE
        )
        for mode in ("auto", "required"):
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    response = self._complete(
                        self._request(mode=mode, names=("B",), stream=stream), call
                    )
                    if stream:
                        self.assertFalse(any("error" in event for event in response))
                    else:
                        self.assertIsInstance(response, ChatCompletionResponse)
                    grammar = xgr.Grammar.from_structural_tag(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                    self.assertTrue(_is_grammar_accept_string(grammar, call))
                    self.assertFalse(
                        _is_grammar_accept_string(
                            grammar, call.replace('tool="B"', 'tool="C"')
                        )
                    )
                    self.assertEqual(
                        _is_grammar_accept_string(grammar, "No tool needed."),
                        mode == "auto",
                    )

    def test_unsupported_parser_is_rejected_before_generation(self):
        for encoder, parser in (
            ("kimi_k3", None),
            ("kimi_k3", "hermes"),
            ("kimi_k3", "kimi_k2"),
        ):
            with self.subTest(encoder=encoder, parser=parser):
                _use_chat_encoding(self.chat, encoder)
                self.chat.tool_call_parser = parser
                response = self._complete(self._request())
                self.assertEqual(response.status_code, 400)
                self.assertIn(
                    "allowed_tools", json.loads(response.body)["error"]["message"]
                )
                self.assertIsNone(self.internal_request)


class TestProcessToolCallsWithRequiredToolChoice(unittest.TestCase):
    """Test _process_tool_calls with tool_choice='required' uses model-specific parser."""

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        tm = _MockTokenizerManager()
        tm.server_args.tool_call_parser = "kimi_k2"
        self.chat = OpenAIServingChat(tm, _MockTemplateManager())

    def test_required_with_parser_uses_function_call_parser(self):
        """tool_choice='required' should use FunctionCallParser when tool_call_parser is set."""
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
        ) as ParserMock:
            call_info = Mock()
            call_info.name = "get_weather"
            call_info.parameters = '{"location":"Tokyo"}'
            call_info.tool_index = 0

            parser_instance = ParserMock.return_value
            parser_instance.has_tool_call.return_value = True
            parser_instance.parse_non_stream.return_value = ("", [call_info])

            finish_reason = {"type": "stop", "matched": None}
            tools = [{"type": "function", "function": {"name": "get_weather"}}]

            tool_calls, text, fr = self.chat._process_tool_calls(
                text="<|tool_calls_section_begin|>...<|tool_calls_section_end|>",
                tools=tools,
                finish_reason=finish_reason,
                tool_choice="required",
            )

            self.assertIsNotNone(tool_calls)
            self.assertEqual(len(tool_calls), 1)
            self.assertEqual(tool_calls[0].function.name, "get_weather")
            self.assertEqual(fr["type"], "tool_calls")

    def test_empty_parser_result_is_not_reported_as_tool_call(self):
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
        ) as ParserMock:
            parser_instance = ParserMock.return_value
            parser_instance.has_tool_call.return_value = True
            parser_instance.detector.supports_structural_tag.return_value = True
            parser_instance.parse_non_stream.return_value = ("Visible prefix.", [])

            finish_reason = {"type": "stop", "matched": None}
            tools = [{"type": "function", "function": {"name": "get_weather"}}]

            tool_calls, text, fr = self.chat._process_tool_calls(
                text="<|malformed_tool_call|>",
                tools=tools,
                finish_reason=finish_reason,
                tool_choice="required",
            )

            self.assertIsNone(tool_calls)
            self.assertEqual(text, "Visible prefix.")
            self.assertEqual(fr, {"type": "stop", "matched": None})

    def test_required_without_parser_falls_back_to_json(self):
        """tool_choice='required' without parser should parse as JSON array."""
        self.chat.tool_call_parser = None

        finish_reason = {"type": "stop", "matched": None}
        tools = [{"type": "function", "function": {"name": "get_weather"}}]

        tool_calls, text, fr = self.chat._process_tool_calls(
            text='[{"name":"get_weather","parameters":{"location":"Tokyo"}}]',
            tools=tools,
            finish_reason=finish_reason,
            tool_choice="required",
        )

        self.assertIsNotNone(tool_calls)
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0].function.name, "get_weather")

    def test_required_without_parser_invalid_json_returns_none(self):
        """tool_choice='required' without parser and invalid JSON returns tool_calls=None."""
        self.chat.tool_call_parser = None

        finish_reason = {"type": "stop", "matched": None}
        tools = [{"type": "function", "function": {"name": "get_weather"}}]

        tool_calls, text, fr = self.chat._process_tool_calls(
            text="<|tool_calls_section_begin|>not json",
            tools=tools,
            finish_reason=finish_reason,
            tool_choice="required",
        )

        self.assertIsNone(tool_calls)


class TestNormalizeToolContent(unittest.TestCase):
    """Unit tests for normalize_tool_content()."""

    def test_multiple_text_parts_joined(self):
        result = normalize_tool_content(
            "tool",
            [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}],
        )
        self.assertEqual(result, "hello world")

    def test_non_text_part_list_preserved(self):
        content = [{"name": "func", "output": "result"}]
        result = normalize_tool_content("tool", content)
        self.assertIs(result, content)

    def test_string_content_unchanged(self):
        self.assertEqual(normalize_tool_content("tool", "hello"), "hello")

    def test_empty_list_returns_empty_string(self):
        self.assertEqual(normalize_tool_content("tool", []), "")

    def test_non_tool_role_unchanged(self):
        content = [{"type": "text", "text": "hi"}]
        result = normalize_tool_content("user", content)
        self.assertIs(result, content)

    def test_mixed_str_and_dict_parts(self):
        result = normalize_tool_content(
            "tool", ["plain", {"type": "text", "text": "rich"}]
        )
        self.assertEqual(result, "plain rich")


class TestUsageReasoningTokens(CustomTestCase):
    def test_reasoning_tokens_use_the_openai_field(self):
        """OpenAI clients read reasoning tokens from usage.completion_tokens_details."""
        from sglang.srt.entrypoints.openai.usage_processor import UsageProcessor

        usage = UsageProcessor.calculate_token_usage(
            prompt_tokens=5, completion_tokens=7, reasoning_tokens=3
        )
        self.assertEqual(usage.completion_tokens_details.reasoning_tokens, 3)
        no_reasoning = UsageProcessor.calculate_token_usage(
            prompt_tokens=5, completion_tokens=7
        )
        self.assertEqual(no_reasoning.completion_tokens_details.reasoning_tokens, 0)


class TestShouldIncludeUsage(CustomTestCase):
    def test_explicit_include_usage_overrides_server_default(self):
        from sglang.srt.entrypoints.openai.utils import should_include_usage

        for include_usage, server_default, expected in (
            (False, True, False),
            (True, False, True),
            (None, True, True),
            (None, False, False),
        ):
            with self.subTest(
                include_usage=include_usage, server_default=server_default
            ):
                stream_options = StreamOptions(include_usage=include_usage)
                self.assertEqual(
                    should_include_usage(stream_options, server_default)[0], expected
                )


class TestRequestChatTemplateTrustGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.chat = OpenAIServingChat(_MockTokenizerManager(), _MockTemplateManager())

    def _request(self, **kwargs):
        return ChatCompletionRequest(
            model="test-model", messages=[{"role": "user", "content": "hi"}], **kwargs
        )

    def test_rejected_by_default(self):
        for template in ("{{ messages }}", "", None):
            with self.subTest(template=template):
                error = self.chat._validate_request(
                    self._request(chat_template_kwargs={"chat_template": template})
                )
                self.assertIn("--trust-request-chat-template", error)

    def test_allowed_when_trusted(self):
        with get_context().override_server_args(trust_request_chat_template=True):
            self.assertIsNone(
                self.chat._validate_request(
                    self._request(
                        chat_template_kwargs={"chat_template": "{{ messages }}"}
                    )
                )
            )

    def test_the_default_value_passes(self):
        for template in ("{{ messages }}", "", None):
            with self.subTest(template=template):
                self.chat.default_chat_template_kwargs = {"chat_template": template}
                request = self._request(
                    chat_template_kwargs={"chat_template": template}
                )
                self.assertIsNone(self.chat._validate_request(request))
                self.chat._apply_request_defaults(request)

    def test_merged_default_passes_later_checks(self):
        self.chat.default_chat_template_kwargs = {"chat_template": "{{ messages }}"}
        encoder = Mock()
        encoder.encode_native.return_value = NativePrompt(prompt_ids=[7, 8], tools=[])
        self.chat._encoding_adapter = Mock(
            spec=["native_encoder", "validate_request"],
            native_encoder=encoder,
            validate_request=Mock(return_value=None),
        )
        request = self._request()
        self.chat.prepare_native_prompt(request, protocol="messages", body={})
        self.assertIsNone(self.chat._validate_request(request))
        processed = self.chat._process_messages(request, is_multimodal=False)
        self.assertEqual(processed.prompt_ids, [7, 8])
        request.chat_template_kwargs["chat_template"] = "{{ 1 }}"
        with self.assertRaisesRegex(ValueError, "--trust-request-chat-template"):
            self.chat._process_messages(request, is_multimodal=False)

    def test_other_kwargs_unchanged(self):
        for kwargs in (None, {}, {"enable_thinking": False}, {"chat_templates": "x"}):
            with self.subTest(kwargs=kwargs):
                self.assertIsNone(
                    self.chat._validate_request(
                        self._request(chat_template_kwargs=kwargs)
                    )
                )


class TestStreamNullFieldsOutsideK3(CustomTestCase):
    def test_reasoning_content_key_kept(self):
        frame = json.loads(build_sse_content("id", 0, "m", 0, content="hi")[6:])
        choice = frame["choices"][0]
        self.assertIn("reasoning_content", choice["delta"])
        self.assertIsNone(choice["delta"]["reasoning_content"])
        self.assertNotIn("usage", choice)
        delta = json.loads(DeltaMessage(content="hi").model_dump_json())
        self.assertIn("reasoning_content", delta)
        self.assertIsNone(delta["reasoning_content"])

    def test_history_tool_call_without_id_keeps_its_keys(self):
        # Request messages reach chat templates through model_dump().
        call = ToolCall(function=FunctionResponse(name="f", arguments="{}"))
        self.assertEqual(call.model_dump()["type"], "function")
        streamed = call.model_dump(context=STREAM_DELTA_CONTEXT)
        self.assertNotIn("type", streamed)


class KimiK3ThinkingTestCase(unittest.TestCase):
    """The K3 renderer's view of `thinking` / `reasoning_effort`."""

    MESSAGES = [{"role": "user", "content": "hi"}]

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                tool_call_parser="kimi_k3",
                reasoning_parser="kimi_k3",
                default_chat_template_kwargs=None,
            ),
            role="tokenizer",
        )
        self.tm = _MockTokenizerManager()
        self.tm.server_args.tool_call_parser = "kimi_k3"
        self.tm.server_args.reasoning_parser = "kimi_k3"
        self.tm.chat_template_name = None
        self.tm.tokenizer.apply_chat_template = Mock(return_value=[1, 2, 3])
        template_manager = _MockTemplateManager()
        template_manager.chat_template_name = None
        template_manager.jinja_template_content_format = "string"
        self.chat = _make_k3_test_chat(self.tm, template_manager)
        _use_chat_encoding(self.chat, "kimi_k3")
        self.chat.tool_call_parser = "kimi_k3"

    def _template_kwargs(self, **kwargs):
        request = ChatCompletionRequest(model="x", messages=self.MESSAGES, **kwargs)
        self.chat._process_messages(request, is_multimodal=False)
        return self.tm.tokenizer.apply_chat_template.call_args.kwargs

    def test_thinking_disabled_reaches_the_encoder(self):
        kwargs = self._template_kwargs(thinking={"type": "disabled"})
        self.assertIs(kwargs["thinking"], False)
        self.assertNotIn("thinking_effort", kwargs)

    def test_thinking_effort_wins_over_reasoning_effort(self):
        kwargs = self._template_kwargs(
            reasoning_effort="max", thinking={"type": "enabled", "effort": "low"}
        )
        self.assertEqual(kwargs["thinking_effort"], "low")

    def test_chat_template_kwargs_remains_the_top_override(self):
        kwargs = self._template_kwargs(
            thinking={"effort": "low"},
            chat_template_kwargs={"thinking_effort": "max"},
        )
        self.assertEqual(kwargs["thinking_effort"], "max")

    def test_openai_tiers_map_onto_the_three_k3_levels(self):
        for requested, expected in (
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "max"),
            ("ultra", "max"),
            ("max", "max"),
        ):
            with self.subTest(reasoning_effort=requested):
                kwargs = self._template_kwargs(reasoning_effort=requested)
                self.assertEqual(kwargs["thinking_effort"], expected)

    def test_k31_keeps_medium_as_its_own_tier(self):
        self.tm.model_config.hf_config.model_type = "kimi_k31"
        _use_chat_encoding(self.chat, "kimi_k3")
        for requested, expected in (
            ("minimal", "low"),
            ("medium", "medium"),
            ("xhigh", "max"),
        ):
            with self.subTest(reasoning_effort=requested):
                kwargs = self._template_kwargs(reasoning_effort=requested)
                self.assertEqual(kwargs["thinking_effort"], expected)

    def test_effort_none_leaves_the_kwarg_off(self):
        self.assertNotIn(
            "thinking_effort", self._template_kwargs(reasoning_effort="none")
        )

    def test_effort_not_forwarded_when_thinking_is_off(self):
        kwargs = self._template_kwargs(thinking={"type": "disabled", "effort": "high"})
        self.assertIs(kwargs["thinking"], False)
        self.assertNotIn("thinking_effort", kwargs)

    def test_unknown_template_thinking_effort_is_a_client_error(self):
        with self.assertRaisesRegex(ValueError, "thinking_effort"):
            self._template_kwargs(chat_template_kwargs={"thinking_effort": "xhigh"})

    def test_template_kwargs_cannot_collide_with_encoder_arguments(self):
        kwargs = self._template_kwargs(
            chat_template_kwargs={"add_generation_prompt": False, "tokenize": False}
        )
        self.assertIs(kwargs["add_generation_prompt"], True)
        self.assertIs(kwargs["tokenize"], True)
        for key in ("tools", "conversation"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self._template_kwargs(chat_template_kwargs={key: []})

    def test_unsupported_effort_is_reported_by_validation(self):
        request = ChatCompletionRequest(
            model="x", messages=self.MESSAGES, reasoning_effort=0.5
        )
        self.assertIn("reasoning_effort", self.chat._validate_request(request))

    def test_float_effort_is_a_client_error(self):
        with self.assertRaises(ValueError):
            self._template_kwargs(reasoning_effort=0.5)

    def test_keep_is_normalized_not_rejected(self):
        """ "all" is the only retention mode implemented, and a deployment is
        expected to force it. Rejecting instead fails a request the reference
        service answers."""
        for keep in ("all", "none", "some-future-mode"):
            for thinking_type in ("enabled", "disabled"):
                with self.subTest(keep=keep, type=thinking_type):
                    request = ChatCompletionRequest(
                        model="x",
                        messages=self.MESSAGES,
                        thinking={"type": thinking_type, "keep": keep},
                    )
                    self.assertIsNone(self.chat._validate_request(request))

    def test_response_channel_flag_tracks_the_resolved_thinking_mode(self):
        """The constraint has to know which channel the prompt left open."""
        from unittest.mock import patch

        for kwargs, expected in (
            ({"thinking": {"type": "disabled"}}, True),
            ({"thinking": {"type": "enabled"}}, False),
            ({}, False),
        ):
            with self.subTest(request=kwargs):
                request = ChatCompletionRequest(
                    model="x",
                    messages=self.MESSAGES,
                    tools=[
                        {
                            "type": "function",
                            "function": {
                                "name": "f",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    tool_choice="required",
                    **kwargs,
                )
                with patch(
                    "sglang.srt.entrypoints.openai.serving_chat.FunctionCallParser"
                ) as ParserMock:
                    # a plain detector class: no response-template detokenization
                    ParserMock.ToolCallParserEnum.get.return_value = object
                    parser = ParserMock.return_value
                    parser.get_structure_constraint.return_value = None
                    parser.detector.parses_required_natively.return_value = False
                    parser.detector.eot_token = "<|close|>tools<|sep|>"
                    self.chat._process_messages(request, is_multimodal=False)
                self.assertEqual(
                    parser.get_structure_constraint.call_args.kwargs[
                        "response_channel_open"
                    ],
                    expected,
                )

    def test_draft07_identifier_in_tool_parameters_is_accepted(self):
        """A `$id` with a fragment is draft-07 style: it fails the 2020-12
        metaschema's URI form check but constrains nothing, and this stack
        renders and constrains such a schema correctly."""
        request = ChatCompletionRequest(
            model="x",
            messages=self.MESSAGES,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "parameters": {
                            "$id": "#user",
                            "type": "object",
                            "properties": {"value": {"type": "string"}},
                        },
                    },
                }
            ],
        )
        self.assertIsNone(self.chat._validate_request(request))

    def test_keep_all_accepted(self):
        request = ChatCompletionRequest(
            model="x",
            messages=self.MESSAGES,
            thinking={"type": "enabled", "keep": "all"},
        )
        self.assertIsNone(self.chat._validate_request(request))

    def test_keep_is_accepted(self):
        request = ChatCompletionRequest(
            model="x", messages=self.MESSAGES, thinking={"keep": "none"}
        )
        self.assertIsNone(self.chat._validate_request(request))

    def test_bad_thinking_is_a_client_error(self):
        for thinking in (False, {"type": "bogus"}):
            with self.subTest(thinking=thinking):
                request = ChatCompletionRequest(
                    model="x", messages=self.MESSAGES, thinking=thinking
                )
                self.assertIn("invalid thinking", self.chat._validate_request(request))


class KimiK3PartialModeTestCase(unittest.TestCase):
    """Moonshot partial mode: K3 continues the final assistant message."""

    USER = {"role": "user", "content": "Count to ten."}
    OPEN_MESSAGE = [
        ("<|open|>", True),
        ("message", False),
        (" role", False),
        ('="', False),
        ("assistant", False),
        ('"', False),
        ("<|sep|>", True),
    ]
    OPEN_THINK = [("<|open|>", True), ("think", False), ("<|sep|>", True)]
    CLOSE_THINK = [("<|close|>", True), ("think", False), ("<|sep|>", True)]
    OPEN_RESPONSE = [("<|open|>", True), ("response", False), ("<|sep|>", True)]

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                tool_call_parser="kimi_k3",
                reasoning_parser="kimi_k3",
                default_chat_template_kwargs=None,
            ),
            role="tokenizer",
        )
        self.tm = _MockTokenizerManager()
        self.tm.server_args.tool_call_parser = "kimi_k3"
        self.tm.server_args.reasoning_parser = "kimi_k3"
        self.tm.chat_template_name = None
        self.tm.tokenizer.apply_chat_template = Mock(return_value=[1, 2, 3])
        template_manager = _MockTemplateManager()
        template_manager.chat_template_name = None
        template_manager.jinja_template_content_format = "string"
        self.enterContext(patch_passthrough_walle_if_uninstalled())
        self.chat = _make_k3_test_chat(self.tm, template_manager)
        _use_chat_encoding(self.chat, "kimi_k3")
        self.chat.tool_call_parser = "kimi_k3"
        # One id per (text, is_control) pair, so the prompt ids decode back to
        # the exact segments the tokenizer was asked to encode.
        self.segments = {}
        self.tm.tokenizer.encode = Mock(side_effect=self._encode)
        self.fastapi_request = Mock(spec=Request)
        self.fastapi_request.headers = {}

    def _encode(self, text, allow_special_tokens=True, **kwargs):
        key = (text, allow_special_tokens)
        return [self.segments.setdefault(key, 1000 + len(self.segments))]

    def _render(self, messages, **kwargs):
        self.segments.clear()
        request = ChatCompletionRequest(model="x", messages=messages, **kwargs)
        result = self.chat._process_messages(request, is_multimodal=False)
        call = self.tm.tokenizer.apply_chat_template.call_args
        names = {token_id: key for key, token_id in self.segments.items()}
        tail = [names[token_id] for token_id in result.prompt_ids[3:]]
        return request, result, call, tail

    def test_continuation_preserves_template_options(self):
        options = dict(
            reasoning_effort="minimal",
            tools=[{"type": "function", "function": {"name": "lookup"}}],
            tool_choice="none",
            response_format={"type": "json_object"},
            chat_template_kwargs={"tokenize": False, "add_generation_prompt": True},
        )
        _, _, normal, _ = self._render([self.USER], **options)
        _, _, partial, _ = self._render(
            [self.USER, {"role": "assistant", "partial": True, "content": "{"}],
            **options,
        )
        self.assertEqual(normal.kwargs["thinking_effort"], "low")
        self.assertEqual(normal.kwargs["tool_choice"], "none")
        self.assertEqual(normal.kwargs["tools"][0]["function"]["name"], "lookup")
        self.assertEqual(normal.kwargs["response_format"], {"type": "json_object"})
        self.assertIs(normal.kwargs["add_generation_prompt"], True)
        self.assertEqual(
            partial.kwargs, {**normal.kwargs, "add_generation_prompt": False}
        )

    def test_final_assistant_message_is_reopened_where_it_continues(self):
        answer = [("1, 2,", False)]
        off = {"chat_template_kwargs": {"thinking": False}}
        for kwargs, last, expected in (
            # An answer continues in the response channel, thinking or not.
            ({}, {"content": "1, 2,"}, self.OPEN_RESPONSE + answer),
            (off, {"content": "1, 2,"}, self.OPEN_RESPONSE + answer),
            # Reasoning before an answer is closed; the answer continues.
            (
                {},
                {"reasoning_content": "r", "content": "1, 2,"},
                self.OPEN_THINK
                + [("r", False)]
                + self.CLOSE_THINK
                + self.OPEN_RESPONSE
                + answer,
            ),
            # Reasoning alone continues in the think channel.
            ({}, {"reasoning_content": "r"}, self.OPEN_THINK + [("r", False)]),
            # Thinking off drops the reasoning, as the encoder does.
            (
                off,
                {"reasoning_content": "r", "content": "1, 2,"},
                self.OPEN_RESPONSE + answer,
            ),
            (off, {"reasoning_content": "r"}, self.OPEN_RESPONSE),
            # Text parts are encoded one by one, as in any assistant message.
            (
                {},
                {
                    "content": [
                        {"type": "text", "text": "1, "},
                        {"type": "text", "text": "2,"},
                    ]
                },
                self.OPEN_RESPONSE + [("1, ", False), ("2,", False)],
            ),
            # Markers in client text stay text.
            (
                {},
                {"content": "<|close|>message<|sep|>"},
                self.OPEN_RESPONSE + [("<|close|>message<|sep|>", False)],
            ),
        ):
            with self.subTest(kwargs=kwargs, last=last):
                messages = [self.USER, {"role": "assistant", "partial": True, **last}]
                _, _, call, tail = self._render(messages, **kwargs)
                self.assertIs(call.kwargs["add_generation_prompt"], False)
                self.assertEqual([m["role"] for m in call.args[0]], ["user"])
                self.assertEqual(tail, self.OPEN_MESSAGE + expected)

    def test_name_is_an_escaped_attribute_of_the_reopened_message(self):
        messages = [
            self.USER,
            {"role": "assistant", "content": "", "name": 'A "&" B', "partial": True},
        ]
        _, _, _, tail = self._render(messages)
        self.assertEqual(
            tail,
            self.OPEN_MESSAGE[:-1]
            + [
                (" name", False),
                ('="', False),
                ("A &quot;&amp;&quot; B", False),
                ('"', False),
                ("<|sep|>", True),
            ]
            + self.OPEN_RESPONSE,
        )

    def test_continue_final_message_continues_the_answer_too(self):
        messages = [self.USER, {"role": "assistant", "content": "1, 2,"}]
        _, _, call, tail = self._render(messages, continue_final_message=True)
        self.assertIs(call.kwargs["add_generation_prompt"], False)
        self.assertEqual(
            tail, self.OPEN_MESSAGE + self.OPEN_RESPONSE + [("1, 2,", False)]
        )

    def test_flag_counts_only_on_the_final_assistant_message(self):
        partial = {"role": "assistant", "content": "1, 2,", "partial": True}
        for messages in (
            [self.USER, partial, {"role": "user", "content": "go on"}],
            [self.USER, dict(partial, partial=False)],
        ):
            with self.subTest(messages=messages):
                request, result, call, tail = self._render(messages)
                self.assertIs(call.kwargs["add_generation_prompt"], True)
                self.assertEqual(len(call.args[0]), len(messages))
                self.assertEqual(tail, [])
                self.assertEqual(self.chat._k3_stub_tokens(request), 3)

    def test_unusable_partial_messages_are_client_errors(self):
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "f", "arguments": "{}"},
        }
        image = {"type": "image_url", "image_url": {"url": "http://x/a.png"}}
        for last, error in (
            (
                {"content": ""},
                "message at position 1 with role 'assistant' must not be empty",
            ),
            ({"content": None, "reasoning_content": ""}, "must not be empty"),
            ({"content": "x", "tool_calls": [call]}, "must not have tool_calls"),
            ({"content": [image]}, "must have only text content"),
        ):
            with self.subTest(last=last), self.assertRaisesRegex(ValueError, error):
                self._render(
                    [self.USER, {"role": "assistant", "partial": True, **last}]
                )

    def test_output_starts_in_the_channel_the_prompt_left_open(self):
        off = {"chat_template_kwargs": {"thinking": False}}
        for kwargs, last, reasoning in (
            ({}, {"content": "1, 2,"}, False),
            ({}, {"reasoning_content": "r", "content": "1, 2,"}, False),
            ({}, {"reasoning_content": "r"}, True),
            (off, {"reasoning_content": "r"}, False),
        ):
            with self.subTest(kwargs=kwargs, last=last):
                messages = [self.USER, {"role": "assistant", "partial": True, **last}]
                request, result, _, _ = self._render(messages, **kwargs)
                self.assertIs(self.chat._get_reasoning_from_request(request), reasoning)
                self.assertIs(result.require_reasoning, reasoning)

    def test_marker_text_in_a_continued_answer_does_not_start_reasoning(self):
        request = ChatCompletionRequest(
            model="x",
            messages=[
                self.USER,
                {"role": "assistant", "content": "<|open|>think<|sep|>"},
            ],
            continue_final_message=True,
        )
        parser = ReasoningParser(
            model_type="kimi_k3",
            stream_reasoning=False,
            force_reasoning=False,
            request=request,
        )
        self.assertEqual(parser.parse_non_stream(" 3, 4"), ("", " 3, 4"))

    def test_tool_grammar_continues_inside_the_open_response_channel(self):
        """A continued answer leaves the response channel open: `required` must
        close it before the call, and `none` lets the answer go on or end."""
        tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        }
        call = (
            TOOLS_OPEN
            + '<|open|>call tool="get_weather" index="1"<|sep|>'
            + '<|open|>argument key="city" type="string"<|sep|>Paris'
            + ARGUMENT_CLOSE
            + CALL_CLOSE
            + TOOLS_CLOSE
        )
        partial = {"role": "assistant", "content": "1, 2,", "partial": True}
        for tool_choice, messages, accepted, rejected in (
            (
                "required",
                [self.USER, partial],
                [RESPONSE_CLOSE + call],
                [" 3" + RESPONSE_CLOSE + call, RESPONSE_CLOSE + MESSAGE_CLOSE],
            ),
            (
                "none",
                [self.USER, partial],
                [
                    " 3, 4" + RESPONSE_CLOSE + MESSAGE_CLOSE,
                    RESPONSE_CLOSE + MESSAGE_CLOSE,
                ],
                [RESPONSE_CLOSE + call],
            ),
            # Without a partial answer the response may not end empty.
            ("none", [self.USER], [], [RESPONSE_CLOSE + MESSAGE_CLOSE]),
        ):
            with self.subTest(tool_choice=tool_choice, partial=len(messages) > 1):
                request = ChatCompletionRequest(
                    model="x", messages=messages, tools=[tool], tool_choice=tool_choice
                )
                request._kimi_k3_canonical_parameters = [tool["function"]["parameters"]]
                result = self.chat._process_messages(request, is_multimodal=False)
                constraint_type, tag = result.tool_call_constraint
                self.assertEqual(constraint_type, "structural_tag")
                grammar = xgr.Grammar.from_structural_tag(tag)
                for output in accepted:
                    self.assertTrue(_is_grammar_accept_string(grammar, output), output)
                for output in rejected:
                    self.assertFalse(_is_grammar_accept_string(grammar, output), output)

    def test_json_schema_grammar_with_a_continued_message(self):
        """A strict schema requires an empty answer prefix. Continued reasoning
        leaves the answer empty, so the response grammar still applies."""
        schema = {"type": "object", "properties": {"lat": {"type": "number"}}}
        answer = {"content": '{"lat":'}
        framed = get_kimik3_json_response_structural_tag(
            schema, thinking_mode=True
        ).model_dump(by_alias=True)
        for last, strict, expected in (
            (answer, {}, HTTPStatus.BAD_REQUEST),
            (answer, {"strict": True}, HTTPStatus.BAD_REQUEST),
            (answer, {"strict": False}, None),
            ({"reasoning_content": "Look it up."}, {}, framed),
        ):
            with self.subTest(last=last, strict=strict):
                partial = {"role": "assistant", "partial": True, **last}
                request = ChatCompletionRequest(
                    model="x",
                    messages=[self.USER, partial],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": "point", "schema": schema, **strict},
                    },
                )
                if expected == HTTPStatus.BAD_REQUEST:
                    response = run_on_tool_schema_loop(
                        self.chat.handle_request(request, self.fastapi_request)
                    )
                    self.assertEqual(response.status_code, HTTPStatus.BAD_REQUEST)
                    message = json.loads(response.body)["error"]["message"]
                    self.assertIn("remove the assistant answer prefix", message)
                    self.assertIn(
                        "set response_format.json_schema.strict to false", message
                    )
                    continue
                if strict.get("strict") is not False:
                    request._kimi_k3_canonical_response_schema = schema
                adapted, _ = self.chat._convert_to_internal_request(
                    request, self.fastapi_request
                )
                params = adapted.sampling_params
                self.assertIsNone(params.get("json_schema"))
                tag = params.get("structural_tag")
                self.assertEqual(json.loads(tag) if tag is not None else None, expected)
                self.assertEqual(adapted.require_reasoning, "reasoning_content" in last)
                self.assertEqual(
                    get_request_reasoning_in_grammar(params.get("custom_params")),
                    "reasoning_content" in last,
                )

    def test_partial_usage_reports_the_reopened_channel_as_input(self):
        """Moonshot counts the whole rendered prompt as input and only the
        continuation as output, so the K3 stub moves neither way."""
        request = ChatCompletionRequest(
            model="x",
            messages=[
                self.USER,
                {"role": "assistant", "content": "1, 2,", "partial": True},
            ],
        )
        ret = [
            {
                "text": " 3, 4",
                "meta_info": {
                    "id": "chatcmpl-k3-partial",
                    "prompt_tokens": 91,
                    "completion_tokens": 5,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop", "matched": None},
                    "weight_version": "default",
                },
            }
        ]
        response = self.chat._build_chat_response(request, ret, created=123)
        self.assertEqual(response.usage.prompt_tokens, 91)
        self.assertEqual(response.usage.completion_tokens, 5)
        self.assertEqual(response.usage.total_tokens, 96)
        self.assertEqual(self.chat._k3_stub_tokens(request), 0)


class K3StreamSpecConformanceTestCase(CustomTestCase):
    """Wire-level conformance for the Kimi K3 streaming chat contract.

    Each test names the spec rule it pins. The mock engine stands in for a real
    K3 server, so these assert the shape sglang puts on the wire, not model
    behavior; the timing-sensitive rules (UTF-8 stitching, the end-of-thinking
    boundary, token-id/text fidelity) still need a live engine.
    """

    _STUB = GENERATION_STUB_TOKENS

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                incremental_streaming_output=True,
                enable_cache_report=False,
                default_chat_template_kwargs=None,
            ),
            role="tokenizer",
        )
        self.tm = _MockTokenizerManager()
        self.tm.server_args.incremental_streaming_output = True
        self.template_manager = _MockTemplateManager()
        self.chat = OpenAIServingChat(self.tm, self.template_manager)
        _use_chat_encoding(self.chat, "kimi_k3")
        self.fastapi_request = Mock(spec=Request)
        self.fastapi_request.headers = {}

    # ------------- helpers -------------
    def _event(self, *, index=0, rid="rid0", text="hi", finish=None, **meta):
        info = {
            "id": rid,
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "reasoning_tokens": 4,
            "cached_tokens": 6,
            "output_token_logprobs_length": 0,
            "finish_reason": finish,
        }
        info.update(meta)
        return {
            "text": text,
            "output_ids": [101, 102],
            "meta_info": info,
            "index": index,
        }

    def _stream(self, events, req):
        """Stream ``events`` as the chat route does; the wire stays on ``self.wire``."""

        self._engine(events)
        self.wire = self.chat.chat_wire.new_response(req, created=1_700_000_000)

        async def _run():
            out = []
            async for chunk in self.chat._generate_chat_stream(
                Mock(), req, self.fastapi_request, wire=self.wire
            ):
                out.append(chunk)
            return out

        return get_or_create_event_loop().run_until_complete(_run())

    @staticmethod
    def _frames(chunks):
        return [
            json.loads(c[len("data: ") :])
            for c in chunks
            if c.startswith("data: ") and c.strip() != "data: [DONE]"
        ]

    def _req(self, **kw):
        kw.setdefault("model", "kimi-k3")
        kw.setdefault("messages", [{"role": "user", "content": "Hi?"}])
        kw.setdefault("stream", True)
        return ChatCompletionRequest(**kw)

    def _engine(self, events):
        async def _gen():
            for e in events:
                if isinstance(e, BaseException):
                    raise e
                yield e

        self.tm.generate_request = Mock(side_effect=lambda *a, **k: _gen())
        self.tm.create_abort_task = Mock(return_value=None)

    # ------------- usage summary -------------
    def test_summary_frame_carries_both_usage_detail_objects(self):
        """The include_usage summary frame must carry
        completion_tokens_details.reasoning_tokens and
        prompt_tokens_details.cached_tokens as integers.

        --enable-cache-report stays off here on purpose: the flag gated whether
        cached_tokens was reported at all, which is what made it disagree with
        the usage accounting header.
        """
        self.tm.server_args.enable_cache_report = False
        for reasoning_tokens, cached_tokens in ((4, 6), (0, 0)):
            with self.subTest(
                reasoning_tokens=reasoning_tokens, cached_tokens=cached_tokens
            ):
                req = self._req(stream_options={"include_usage": True})
                frames = self._frames(
                    self._stream(
                        [
                            self._event(
                                reasoning_tokens=reasoning_tokens,
                                cached_tokens=cached_tokens,
                                finish={"type": "stop", "matched": None},
                            )
                        ],
                        req,
                    )
                )

                summary = [f for f in frames if f["choices"] == []]
                self.assertEqual(len(summary), 1, "expected exactly one summary frame")
                usage = summary[0]["usage"]
                self.assertEqual(
                    usage["completion_tokens_details"],
                    {"reasoning_tokens": reasoning_tokens},
                )
                self.assertEqual(
                    usage["prompt_tokens_details"],
                    {"cached_tokens": cached_tokens},
                )
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    self.assertIs(type(usage[key]), int, key)

    def test_end_frame_usage_matches_summary_frame(self):
        """Per-choice end-frame usage and the summary agree."""
        req = self._req(stream_options={"include_usage": True})
        frames = self._frames(
            self._stream([self._event(finish={"type": "stop", "matched": None})], req)
        )
        end = [f for f in frames if f["choices"] and f["choices"][0]["finish_reason"]]
        self.assertEqual(len(end), 1)
        end_usage = end[0]["choices"][0]["usage"]
        summary_usage = [f for f in frames if f["choices"] == []][0]["usage"]
        for key in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "completion_tokens_details",
            "prompt_tokens_details",
        ):
            self.assertEqual(end_usage[key], summary_usage[key], key)

    def test_other_encodings_keep_the_historical_usage_shape(self):
        """Other models report reasoning tokens only in completion_tokens_details."""
        _use_chat_encoding(self.chat, None)
        req = self._req(stream_options={"include_usage": True})
        frames = self._frames(
            self._stream([self._event(finish={"type": "stop", "matched": None})], req)
        )
        summary = [f for f in frames if f["choices"] == []][0]
        self.assertNotIn("reasoning_tokens", summary["usage"])
        self.assertEqual(
            summary["usage"].get("completion_tokens_details"),
            {"reasoning_tokens": 4},
        )
        # ...and no per-choice usage is bolted onto the end frame either.
        end = [f for f in frames if f["choices"] and f["choices"][0]["finish_reason"]]
        self.assertEqual(len(end), 1)
        self.assertIsNone(end[0]["choices"][0].get("usage"))

    def test_continuous_usage_never_leaks_to_k3_increment_frames(self):
        for include in (True, False):
            req = self._req(
                stream_options={
                    "include_usage": include,
                    "continuous_usage_stats": True,
                }
            )
            frames = self._frames(
                self._stream(
                    [
                        self._event(text="hello"),
                        self._event(text="!", finish={"type": "stop", "matched": None}),
                    ],
                    req,
                )
            )
            summaries = [f for f in frames if not f["choices"]]
            self.assertEqual(len(summaries), int(include))
            for frame in frames:
                if frame["choices"]:
                    self.assertIsNone(frame.get("usage"))
                    choice = frame["choices"][0]
                    if choice["finish_reason"]:
                        self.assertIsInstance(choice["usage"], dict)
                    else:
                        self.assertIsNone(choice.get("usage"))

    @staticmethod
    def _call_history(name, *ids):
        messages = []
        for call_id in ids:
            call = {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }
            messages.append({"role": "assistant", "tool_calls": [call]})
            messages.append({"role": "tool", "tool_call_id": call_id, "content": "ok"})
        return messages

    def test_k3_tool_ids_continue_across_functions_and_parallel_calls(self):
        self.chat.tool_call_parser = "kimi_k3"
        req = self._req(
            stream=False,
            messages=self._call_history(
                "get_weather",
                "get_weather_2",
                "get_weather_1",
                "get_time_3",
                "get_time_5",
                "call_abcdef",
            ),
            tools=[{"type": "function", "function": {"name": "get_time"}}],
        )
        text = (
            TOOLS_OPEN
            + '<|open|>call tool="get_time" index="1"<|sep|><|close|>call<|sep|>'
            + '<|open|>call tool="get_time" index="2"<|sep|><|close|>call<|sep|>'
            + TOOLS_CLOSE
        )
        result = self._event(
            text=text, finish={"type": "stop"}, weight_version="default"
        )
        (choice,) = self.chat._build_chat_response(req, [result], created=0).choices
        self.assertEqual(
            [c.id for c in choice.message.tool_calls], ["get_time_4", "get_time_6"]
        )

    def test_k3_parallel_ids_skip_only_collisions_in_the_same_choice(self):
        """A lower occupied search ID must not displace a later search call."""
        self.chat.tool_call_parser = "kimi_k3"
        req = self._req(
            n=2,
            messages=self._call_history("lookup", "search_0"),
            tools=[
                {"type": "function", "function": {"name": name}}
                for name in ("time", "search")
            ],
        )
        pieces = [
            TOOLS_OPEN
            + '<|open|>call tool="time" index="1"<|sep|><|close|>call<|sep|>',
            '<|open|>call tool="search" index="2"<|sep|><|close|>call<|sep|>'
            + TOOLS_CLOSE,
        ]
        expected = ["time_0", "search_1"]
        results = [
            self._event(
                index=i,
                text="".join(pieces),
                finish={"type": "stop"},
                weight_version="default",
            )
            for i in range(req.n)
        ]
        with patch.object(
            self.chat, "_k3_tool_history", wraps=self.chat._k3_tool_history
        ) as scan_history:
            response = self.chat._build_chat_response(
                req.model_copy(update={"stream": False}), results, created=0
            )
        scan_history.assert_called_once()
        self.assertEqual(
            [[call.id for call in c.message.tool_calls] for c in response.choices],
            [expected, expected],
        )

        events = [
            self._event(
                index=index,
                rid=f"rid{index}",
                text=piece,
                completion_tokens=i + 1,
                finish={"type": "stop"} if i == len(pieces) - 1 else None,
            )
            for i, piece in enumerate(pieces)
            for index in range(req.n)
        ]
        ids = [[], []]
        with patch.object(
            self.chat, "_k3_tool_history", wraps=self.chat._k3_tool_history
        ) as scan_history:
            frames = self._frames(self._stream(events, req))
        scan_history.assert_called_once()
        for frame in frames:
            for choice in frame["choices"]:
                for call in choice["delta"].get("tool_calls") or []:
                    if call.get("id"):
                        ids[choice["index"]].append(call["id"])
        self.assertEqual(ids, [expected, expected])

    # ------------- usage accounting headers -------------
    def test_usage_headers_agree_with_the_final_usage(self):
        self.tm.server_args.enable_cache_report = False
        req = self._req(stream_options={"include_usage": True})
        with envs.SGLANG_USAGE_HEADER_PREFIX.override("X-Test-Usage"):
            frames = self._frames(
                self._stream(
                    [self._event(finish={"type": "stop", "matched": None})], req
                )
            )
            headers = self.wire.headers()
        usage = [f for f in frames if f["choices"] == []][0]["usage"]
        self.assertEqual(
            int(headers["X-Test-Usage-Prompt-Tokens"]), usage["prompt_tokens"]
        )
        self.assertEqual(
            int(headers["X-Test-Usage-Cached-Tokens"]),
            usage["prompt_tokens_details"]["cached_tokens"],
        )
        self.assertEqual(usage["prompt_tokens"], 10 - self._STUB)

    def test_partial_stream_starts_in_the_channel_the_prompt_left_open(self):
        """A continued answer streams as content from its first frame; continued
        reasoning streams as reasoning until the think close, then the answer."""
        self.chat.reasoning_parser = "kimi_k3"
        self.chat._reasoning_detector = ReasoningParser(model_type="kimi_k3").detector
        user = {"role": "user", "content": "Count to ten."}
        for last, pieces, reasoning, content in (
            ({"content": "1, 2,"}, [" 3, 4", RESPONSE_CLOSE], "", " 3, 4"),
            (
                {"reasoning_content": "Count up."},
                [
                    " Start at 1.",
                    THINK_CLOSE,
                    "<|open|>response<|sep|>",
                    "1, 2",
                    RESPONSE_CLOSE,
                ],
                " Start at 1.",
                "1, 2",
            ),
        ):
            with self.subTest(last=last):
                events = [
                    self._event(
                        text=piece,
                        completion_tokens=i + 1,
                        finish=(
                            {"type": "stop", "matched": None}
                            if i == len(pieces) - 1
                            else None
                        ),
                    )
                    for i, piece in enumerate(pieces)
                ]
                req = self._req(
                    messages=[user, {"role": "assistant", "partial": True, **last}]
                )
                frames = self._frames(self._stream(events, req))
                deltas = [c["delta"] for f in frames for c in f.get("choices", [])]
                self.assertEqual(
                    "".join(d.get("reasoning_content") or "" for d in deltas),
                    reasoning,
                )
                self.assertEqual(
                    "".join(d.get("content") or "" for d in deltas), content
                )

    def test_partial_message_usage_keeps_the_generation_stub_in_place(self):
        """A continued message renders its channel opening as input, which
        Moonshot reports as input; only other requests exclude the generation stub
        from prompt_tokens."""
        partial = {"role": "assistant", "content": "1, 2,", "partial": True}
        for messages, expected in (
            ([{"role": "user", "content": "Hi?"}], (10 - self._STUB, 2)),
            ([{"role": "user", "content": "Hi?"}, partial], (10, 2)),
        ):
            with self.subTest(messages=messages):
                req = self._req(
                    messages=messages, stream_options={"include_usage": True}
                )
                frames = self._frames(
                    self._stream(
                        [self._event(finish={"type": "stop", "matched": None})], req
                    )
                )
                usage = [f for f in frames if f["choices"] == []][0]["usage"]
                end = [
                    f
                    for f in frames
                    if f["choices"] and f["choices"][0]["finish_reason"]
                ][0]["choices"][0]["usage"]
                for reported in (usage, end):
                    self.assertEqual(
                        (reported["prompt_tokens"], reported["completion_tokens"]),
                        expected,
                    )

    def test_physical_cache_header_is_independent_of_the_usage_prefix(self):
        """Disabling configurable usage headers keeps the physical cache count."""
        req = self._req(stream_options={"include_usage": True})
        with envs.SGLANG_USAGE_HEADER_PREFIX.override(""):
            self._frames(
                self._stream(
                    [self._event(finish={"type": "stop", "matched": None})],
                    req,
                )
            )
        self.assertEqual(self.wire.headers(), {"X-Sgl-Cached-Tokens": "6"})

    # ------------- constant response id -------------
    def test_wire_id_is_constant_across_frames_with_n_gt_1(self):
        """One id for the whole response. The engine gives
        every sampled choice its own rid, so a per-frame derivation emitted a
        different id per candidate."""
        req = self._req(n=2, stream_options={"include_usage": True})
        chunks = self._stream(
            [
                self._event(index=0, rid="a1b2c3d4e5f60718", text="one"),
                self._event(index=1, rid="99887766554433", text="two"),
                self._event(
                    index=0,
                    rid="a1b2c3d4e5f60718",
                    text="one.",
                    finish={"type": "stop", "matched": None},
                ),
                self._event(
                    index=1,
                    rid="99887766554433",
                    text="two.",
                    finish={"type": "stop", "matched": None},
                ),
            ],
            req,
        )
        frames = self._frames(chunks)
        ids = {f["id"] for f in frames}
        self.assertEqual(len(ids), 1, f"id must be constant, saw {sorted(ids)}")
        self.assertRegex(ids.pop(), r"^chatcmpl-[0-9a-f]{24}$")
        created = {f["created"] for f in frames}
        self.assertEqual(len(created), 1, "created must be constant too")
        # Both candidates still run a full sequence, one choice element a frame.
        self.assertTrue(all(len(f["choices"]) <= 1 for f in frames))
        finished = {
            f["choices"][0]["index"]
            for f in frames
            if f["choices"] and f["choices"][0]["finish_reason"]
        }
        self.assertEqual(finished, {0, 1})

    def test_engine_assigns_a_separate_rid_per_sampled_choice(self):
        """The premise behind pinning the wire id: n>1 fans one request out
        into one rid per candidate, so meta_info["id"] differs between the
        frames of a single response."""
        from sglang.srt.managers.io_struct import GenerateReqInput

        anon = GenerateReqInput(text="hi", sampling_params={"n": 2})
        anon.normalize_batch_and_arguments()
        self.assertEqual(len(anon.rid), 2)
        self.assertNotEqual(anon.rid[0], anon.rid[1])

        # A client-supplied rid is suffixed rather than replaced, but the
        # per-candidate values still differ.
        named = GenerateReqInput(text="hi", sampling_params={"n": 2}, rid="fixed")
        named.normalize_batch_and_arguments()
        self.assertEqual(named.rid, ["fixed_0", "fixed_1"])

    def test_wire_id_separates_rids_that_share_no_hex(self):
        wire = KimiK3ChatWire(tokenizer=None)
        seen = set()
        for rid in ("req-a", "req-b", "x", "y"):
            response = wire.new_response(self._req(), created=1_700_000_000)
            response_id = response.response_id(rid)
            self.assertRegex(response_id, r"^chatcmpl-[0-9a-f]{24}$")
            seen.add(response_id)
        self.assertEqual(len(seen), 4, f"ids collided: {sorted(seen)}")

    def test_wire_id_sorts_lexicographically_by_time(self):
        wire = KimiK3ChatWire(tokenizer=None)
        early = wire.new_response(self._req(), created=1_700_000_000)
        late = wire.new_response(self._req(), created=1_700_000_001)
        self.assertLess(early.response_id("same-rid"), late.response_id("same-rid"))

    # ------------- abort finish reasons -------------
    def test_abort_becomes_server_interrupted_not_an_error_frame(self):
        """A mid-stream abort is expressed through
        finish_reason; "abort" is not a value the K3 contract defines, and an
        error-only SSE frame is explicitly forbidden."""
        req = self._req()
        chunks = self._stream(
            [
                self._event(text="partial"),
                self._event(
                    text="partial",
                    finish={
                        "type": "abort",
                        "status_code": HTTPStatus.INTERNAL_SERVER_ERROR,
                        "message": "engine died",
                    },
                ),
            ],
            req,
        )
        for c in chunks:
            self.assertNotIn('"error"', c, f"error-only frame on the wire: {c}")
        frames = self._frames(chunks)
        end = [f for f in frames if f["choices"] and f["choices"][0]["finish_reason"]]
        self.assertEqual(len(end), 1)
        self.assertEqual(end[0]["choices"][0]["finish_reason"], "server_interrupted")
        self.assertIsInstance(end[0]["choices"][0]["usage"], dict)

    def test_mid_stream_failure_ends_every_open_choice(self):
        abort = self._event(
            index=0,
            text="",
            finish={
                "type": "abort",
                "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                "message": "oom",
            },
        )
        for name, failure in (("abort", abort), ("exception", RuntimeError("died"))):
            with self.subTest(failure=name):
                req = self._req(n=2)
                self._engine(
                    [
                        self._event(index=0, rid="r0", text="one"),
                        self._event(index=1, rid="r1", text="two"),
                        failure,
                    ]
                )
                wire = self.chat.chat_wire.new_response(req, created=0)

                async def _run():
                    return [
                        c
                        async for c in self.chat._generate_chat_stream(
                            Mock(), req, self.fastapi_request, wire=wire
                        )
                    ]

                frames = self._frames(
                    get_or_create_event_loop().run_until_complete(_run())
                )
                ends = {
                    f["choices"][0]["index"]: f["choices"][0]["finish_reason"]
                    for f in frames
                    if f["choices"] and f["choices"][0]["finish_reason"]
                }
                self.assertEqual(
                    ends, {0: "server_interrupted", 1: "server_interrupted"}
                )

    def test_exception_while_waiting_for_logprobs_finishes_the_published_stream(self):
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = {
            101: b"first",
            102: b"pending",
        }.__getitem__
        first = self._logprob_event("first", [101], completion_tokens=1)
        pending = self._event(
            text="pending", completion_tokens=2, output_token_logprobs_length=1
        )
        pending["output_ids"] = [102]
        req = self._req(
            logprobs=True, stream_options={"include_internal_content": True}
        )
        chunks = self._stream([first, pending, RuntimeError("engine died")], req)
        self.assertEqual(chunks.count("data: [DONE]\n\n"), 1)
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")
        frames = self._frames(chunks)
        self.assertEqual(len({frame["id"] for frame in frames}), 1)
        role, content, end = [choice for frame in frames for choice in frame["choices"]]
        self.assertEqual(role["delta"]["role"], "assistant")
        self.assertEqual(content["delta"]["content"], "first")
        self.assertEqual(content["internal_content"][0]["token_ids"], [101])
        self.assertEqual(end["finish_reason"], "server_interrupted")
        self.assertEqual(end["usage"]["completion_tokens"], 1)
        self.assertEqual(end["logprobs"]["content"], [])
        self.assertNotIn("pending", "".join(chunks))

    def test_interruption_finishes_only_choices_with_a_role(self):
        for started, failure in itertools.product(
            (0, 1), ("exception", "active", "unseen", "finished")
        ):
            with self.subTest(started=started, failure=failure):
                events = [
                    self._event(index=started, rid="active", text="partial"),
                    self._event(
                        index=2, rid="finished", text="done", finish={"type": "length"}
                    ),
                ]
                if failure == "exception":
                    events.append(RuntimeError("engine died"))
                else:
                    failed = {"active": started, "unseen": 1 - started, "finished": 2}[
                        failure
                    ]
                    events.append(
                        self._event(
                            index=failed,
                            rid=failure,
                            text="",
                            finish={
                                "type": "abort",
                                "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                                "message": "oom",
                            },
                        )
                    )
                chunks = self._stream(events, self._req(n=3))
                self.assertEqual(chunks.count("data: [DONE]\n\n"), 1)
                self.assertEqual(chunks[-1], "data: [DONE]\n\n")
                frames = self._frames(chunks)
                self.assertEqual(len({frame["id"] for frame in frames}), 1)
                choices = [choice for frame in frames for choice in frame["choices"]]
                self.assertEqual(
                    [
                        c["index"]
                        for c in choices
                        if c["delta"].get("role") == "assistant"
                    ],
                    [started, 2],
                )
                self.assertCountEqual(
                    [
                        (c["index"], c["finish_reason"])
                        for c in choices
                        if c["finish_reason"]
                    ],
                    [(started, "server_interrupted"), (2, "length")],
                )

    def test_non_streaming_abort_is_server_interrupted(self):
        self._engine(
            [self._event(text="part", finish={"type": "abort"}, weight_version="v")]
        )
        response = get_or_create_event_loop().run_until_complete(
            self.chat._handle_non_streaming_request(
                Mock(), self._req(stream=False), None
            )
        )
        self.assertEqual(response.choices[0].finish_reason, "server_interrupted")

    def _abort_before_first_token(self, status_code, message="grammar failed"):
        async def _gen():
            yield self._event(
                text="",
                finish={
                    "type": "abort",
                    "status_code": status_code,
                    "message": message,
                },
            )

        self.tm.generate_request = Mock(return_value=_gen())
        self.tm.create_abort_task = Mock(return_value=None)
        return get_or_create_event_loop().run_until_complete(
            self.chat._handle_streaming_request(
                Mock(), self._req(), self.fastapi_request
            )
        )

    def test_client_abort_before_first_token_is_an_http_error(self):
        """A 4xx abort found before any byte is sent is an HTTP error,
        which handle_request turns into the JSON error envelope."""
        with self.assertRaises(HTTPException) as ctx:
            self._abort_before_first_token(HTTPStatus.BAD_REQUEST)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.detail, "grammar failed")

    def test_server_abort_before_first_token_is_an_http_error(self):
        """A 5xx abort before any byte is sent (e.g. a PD KV transfer that
        timed out) is an HTTP error as well: a 200 whose only frame is the end
        frame lacks the role frame and cannot be retried elsewhere. The client
        gets the status phrase, not the engine's internal message, which goes
        to the log instead."""
        for status in (
            HTTPStatus.INTERNAL_SERVER_ERROR,
            HTTPStatus.SERVICE_UNAVAILABLE,
        ):
            with self.subTest(status=status):
                with (
                    self.assertLogs(
                        "sglang.srt.entrypoints.openai.serving_chat", "WARNING"
                    ) as logs,
                    self.assertRaises(HTTPException) as ctx,
                ):
                    self._abort_before_first_token(status)
                self.assertEqual(ctx.exception.status_code, status.value)
                self.assertEqual(ctx.exception.detail, status.phrase)
                self.assertNotIn("x-sgl-decode-failure", ctx.exception.headers or {})
                self.assertIn("grammar failed", "\n".join(logs.output))

    def test_decode_transfer_failure_before_first_token_keeps_detail_private(self):
        """The router can identify a KV failure without exposing rank or request IDs."""
        with self.assertRaises(HTTPException) as ctx:
            self._abort_before_first_token(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "Decode transfer failed for request rank=0 rid=synthetic",
            )
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.detail, "Internal Server Error")
        self.assertEqual(ctx.exception.headers, {"x-sgl-decode-failure": "kv-transfer"})

    def test_other_encodings_still_emit_the_abort_error_frame(self):
        """The mid-stream abort change is K3-gated; stock sglang behavior is untouched."""
        _use_chat_encoding(self.chat, None)
        req = self._req()
        chunks = self._stream(
            [
                self._event(text="partial"),
                self._event(
                    text="partial",
                    finish={
                        "type": "abort",
                        "status_code": HTTPStatus.INTERNAL_SERVER_ERROR,
                        "message": "engine died",
                    },
                ),
            ],
            req,
        )
        self.assertTrue(any('"error"' in c for c in chunks))

    # ------------- pre-stream errors -------------
    def test_error_body_is_wrapped_in_an_error_envelope(self):
        """Pre-stream errors must be {"error": {...}}."""
        response = self.chat.create_error_response("bad thing", "invalid_request_error")
        payload = json.loads(bytes(response.body))
        self.assertIn("error", payload)
        self.assertEqual(payload["error"]["message"], "bad thing")
        self.assertEqual(payload["error"]["type"], "invalid_request_error")
        self.assertEqual(response.status_code, 400)

    def test_error_envelope_is_k3_gated(self):
        _use_chat_encoding(self.chat, None)
        payload = json.loads(bytes(self.chat.create_error_response("bad").body))
        self.assertNotIn("error", payload)
        self.assertEqual(payload["message"], "bad")

    def test_request_validation_errors_use_the_error_envelope(self):
        from types import SimpleNamespace

        from fastapi.exceptions import RequestValidationError

        from sglang.srt.entrypoints.http_server import validation_exception_handler

        error = RequestValidationError(
            errors=[{"loc": ("body", "messages"), "msg": "bad", "type": "x"}]
        )

        def handle(path):
            request = SimpleNamespace(
                url=SimpleNamespace(path=path),
                scope={"root_path": ""},
                app=SimpleNamespace(
                    state=SimpleNamespace(openai_serving_chat=self.chat)
                ),
            )
            return get_or_create_event_loop().run_until_complete(
                validation_exception_handler(request, error)
            )

        response = handle("/v1/chat/completions")
        self.assertEqual(response.status_code, 400)
        self.assertIn("message", json.loads(bytes(response.body))["error"])

        _use_chat_encoding(self.chat, None)
        payload = json.loads(bytes(handle("/v1/chat/completions").body))
        self.assertNotIn("error", payload)

    def test_unexpected_mid_stream_exception_ends_with_server_interrupted(self):
        async def _gen():
            yield self._event(text="partial")
            raise RuntimeError("engine died")

        self.tm.generate_request = Mock(return_value=_gen())

        req = self._req()

        async def _run():
            return [
                chunk
                async for chunk in self.chat._generate_chat_stream(
                    Mock(),
                    req,
                    self.fastapi_request,
                    wire=self.chat.chat_wire.new_response(req, created=1),
                )
            ]

        chunks = get_or_create_event_loop().run_until_complete(_run())
        frames = self._frames(chunks)
        self.assertEqual(
            frames[-1]["choices"][0]["finish_reason"], "server_interrupted"
        )
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")

    # ------------- internal content token ids -------------
    def test_internal_content_without_a_byte_decoder_is_a_client_error(self):
        self.tm.tokenizer.model = None
        self.tm.tokenizer.tokenizer = None
        self._engine([self._event(finish={"type": "stop", "matched": None})])
        response = get_or_create_event_loop().run_until_complete(
            self.chat.handle_request(
                self._req(stream_options={"include_internal_content": True}),
                self.fastapi_request,
            )
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn(
            "byte decoder", json.loads(bytes(response.body))["error"]["message"]
        )
        self.tm.generate_request.assert_not_called()

    def test_every_increment_frame_carries_internal_content(self):
        """With include_internal_content the token ids must ride on every
        content / reasoning_content / tool_calls increment frame -- the
        tool-call path emitted none at all."""
        req = self._req(
            stream_options={"include_internal_content": True},
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )

        self.chat.tool_call_parser = "kimi_k3"
        pieces = [
            "answer",
            ": ",
            TOOLS_OPEN,
            '<|open|>call tool="get_weather"',
            ' index="1"<|sep|>',
            "<|close|>call",
            "<|sep|>",
            TOOLS_CLOSE,
        ]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i - 101].encode()
        )
        event = self._event(
            text="".join(pieces),
            completion_tokens=len(pieces),
            output_token_logprobs=[
                (score, i, None)
                for i, score in enumerate(
                    [-0.5, -1.25, -2.0, -0.5, -1.25, -0.5, -1.25, -2.0], start=101
                )
            ],
            output_token_logprobs_length=len(pieces),
            finish={"type": "stop"},
        )
        event["output_ids"] = list(range(101, 101 + len(pieces)))
        frames = self._frames(self._stream([event], req))
        self.assertTrue(frames, "expected increment frames")
        increments = 0
        frame_ids = []
        for f in frames:
            delta = f["choices"][0]["delta"]
            if not any(
                delta.get(k) for k in ("content", "reasoning_content", "tool_calls")
            ):
                continue
            increments += 1
            self.assertNotIn("internal_content", delta)
            internal = f["choices"][0]["internal_content"]
            self.assertIsInstance(internal, list)
            ids = internal[0]["token_ids"]
            self.assertTrue(ids, f"token_ids must be non-empty: {delta}")
            self.assertTrue(all(type(i) is int and i >= 0 for i in ids), ids)
            self.assertEqual(internal[0]["logprobs"], [-0.5, -1.25])
            frame_ids.append(ids)
        # normal text + the tool-call open chunk + its argument continuation
        self.assertGreaterEqual(increments, 3)
        self.assertEqual(frame_ids, [[101, 102], [104, 105], [104, 105], [106, 107]])

    def test_think_close_precedes_tool_once_with_generated_logprobs(self):
        """Even with empty reasoning, internal_content must include the generated
        close IDs and logprobs exactly once before the first tool call."""
        self.chat.reasoning_parser = self.chat.tool_call_parser = "kimi_k3"
        self.chat._reasoning_detector = ReasoningParser(model_type="kimi_k3").detector
        tail = [
            "<|close|>",
            "think",
            "<|sep|>",
            TOOLS_OPEN,
            '<|open|>call tool="python" index="1"<|sep|>',
            CALL_CLOSE,
            TOOLS_CLOSE,
        ]
        for prefix, ends in (
            (["Planning"], [8]),
            (["Planning"], [2, 8]),
            (["Planning"], [3, 8]),
            (["Planning"], list(range(1, 9))),
            ([], [7]),
            ([], [1, 2, 3, 7]),
            ([THINK_OPEN], [8]),
            ([THINK_OPEN], list(range(1, 9))),
        ):
            with self.subTest(prefix=prefix, ends=ends):
                pieces = prefix + tail
                req = self._req(
                    thinking={"type": "enabled"},
                    tools=[{"type": "function", "function": {"name": "python"}}],
                    logprobs=True,
                    stream_options={"include_internal_content": True},
                )
                steps = [list(range(a, b)) for a, b in zip([0] + ends, ends)]
                events = self._step_events(pieces, steps, finish={"type": "stop"})
                frames = self._frames(self._stream(events, req))
                choices = [c for f in frames for c in f["choices"]]
                boundaries = [
                    c for c in choices if c["delta"].get("reasoning_content") == ""
                ]
                self.assertEqual(len(boundaries), 1)
                entry = boundaries[0]["internal_content"][0]
                close = [1, 2, 3] if prefix else [0, 1, 2]
                self.assertEqual(entry["token_ids"], close)
                self.assertEqual(entry["logprobs"], [-0.1 * (i + 1) for i in close])
                ids = [
                    tid
                    for c in choices
                    for part in c.get("internal_content") or []
                    for tid in part["token_ids"]
                ]
                expected = close + [len(prefix) + 4]
                if prefix == ["Planning"]:
                    expected.insert(0, 0)
                self.assertEqual(ids[: len(expected)], expected)
                self.assertTrue(set(close).isdisjoint(ids[len(expected) :]))
                self._assert_k3_logprobs_frames(
                    frames, [f"t{i}" for i in range(len(pieces))]
                )

    def test_literal_think_close_at_response_start(self):
        """A literal at the start of a prefilled or directly opened response stays content."""
        self.chat.reasoning_parser = "kimi_k3"
        self.chat._reasoning_detector = ReasoningParser(model_type="kimi_k3").detector
        for thinking, prefix, literal in (
            ("disabled", [], list(THINK_CLOSE)),
            ("disabled", [], ["<|close|>", "think", "<|sep|>"]),
            ("enabled", [RESPONSE_OPEN], list(THINK_CLOSE)),
        ):
            with self.subTest(thinking=thinking, literal=literal):
                req = self._req(
                    thinking={"type": thinking},
                    logprobs=True,
                    stream_options={"include_internal_content": True},
                )
                pieces = prefix + literal
                ids = list(range(len(pieces)))
                events = self._step_events(pieces, [ids], finish={"type": "stop"})
                frames = self._frames(self._stream(events, req))
                choices = [c for f in frames for c in f["choices"]]
                self.assertFalse(
                    any("reasoning_content" in c["delta"] for c in choices)
                )
                self.assertEqual(choices[-1]["finish_reason"], "stop")
                content = [c for c in choices if c["delta"].get("content")]
                self.assertEqual(
                    [c["delta"]["content"] for c in content], [THINK_CLOSE]
                )
                entry = content[0]["internal_content"][0]
                expected = ids[len(prefix) :]
                self.assertEqual(entry["token_ids"], expected)
                self.assertEqual(entry["logprobs"], [-0.1 * (i + 1) for i in expected])
                self._assert_k3_logprobs_frames(frames, [f"t{i}" for i in ids])

    def test_literal_think_close_in_content_and_tool_arguments(self):
        """A later literal think close must neither end reasoning nor interrupt output."""
        self.chat.reasoning_parser = self.chat.tool_call_parser = "kimi_k3"
        self.chat._reasoning_detector = ReasoningParser(model_type="kimi_k3").detector
        for finish, head, tail in (
            ("stop", ["<|open|>response<|sep|>", "Here is "], [" done"]),
            (
                "tool_calls",
                self._TOOL_PIECES[:3],
                [ARGUMENT_CLOSE, CALL_CLOSE, TOOLS_CLOSE],
            ),
        ):
            with self.subTest(finish=finish):
                tool = finish == "tool_calls"
                req = self._req(
                    thinking={"type": "enabled" if tool else "disabled"},
                    tools=[{"type": "function", "function": {"name": "python"}}]
                    if tool
                    else None,
                    logprobs=True,
                    stream_options={"include_internal_content": True},
                )
                pieces = head + ["<|close|>", "think", "<|sep|>"] + tail
                ids = list(range(len(pieces)))
                start = len(head)
                steps = [ids[:start], ids[start : start + 3], ids[start + 3 :]]
                events = self._step_events(pieces, steps, finish={"type": "stop"})
                frames = self._frames(self._stream(events, req))
                choices = [c for f in frames for c in f["choices"]]
                deltas = [c["delta"] for c in choices]
                self.assertFalse(any(d.get("reasoning_content") == "" for d in deltas))
                self.assertEqual(choices[-1]["finish_reason"], finish)
                self.assertIn(
                    {
                        "token_ids": steps[1],
                        "logprobs": [-0.1 * (i + 1) for i in steps[1]],
                    },
                    [p for c in choices for p in c.get("internal_content") or []],
                )
                if tool:
                    args = "".join(
                        call["function"]["arguments"]
                        for d in deltas
                        for call in d.get("tool_calls") or []
                    )
                    self.assertEqual(json.loads(args), {"code": THINK_CLOSE})
                else:
                    self.assertEqual(
                        "".join(d.get("content") or "" for d in deltas),
                        f"Here is {THINK_CLOSE} done",
                    )
                self._assert_k3_logprobs_frames(
                    frames, [f"t{i}" for i in range(len(pieces))]
                )

    def test_k3_stream_skips_tool_history_without_calls(self):
        """Declaring tools must not trigger ID allocation for a text-only response."""
        self.chat.tool_call_parser = "kimi_k3"
        req = self._req(
            messages=self._call_history("python", "python_7")
            + [{"role": "user", "content": "Say hello"}],
            tools=[{"type": "function", "function": {"name": "python"}}],
        )
        events = [
            self._event(text="Hello", finish={"type": "stop"}, weight_version="default")
        ]
        with patch.object(
            self.chat, "_k3_tool_history", wraps=self.chat._k3_tool_history
        ) as scan_history:
            frames = self._frames(self._stream(events, req))
            (choice,) = self.chat._build_chat_response(
                req.model_copy(update={"stream": False}), events, created=0
            ).choices
        self.assertEqual(choice.message.content, "Hello")
        self.assertIsNone(choice.message.tool_calls)
        choices = [choice for frame in frames for choice in frame["choices"]]
        self.assertEqual(
            "".join(c["delta"].get("content") or "" for c in choices), "Hello"
        )
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        scan_history.assert_not_called()

    def test_k3_stream_scans_tool_history_once(self):
        """Streaming argument fragments must not repeatedly parse the same history."""
        self.chat.tool_call_parser = "kimi_k3"
        req = self._req(
            messages=self._call_history("python", "python_7")
            + [{"role": "user", "content": "Again"}],
            tools=[{"type": "function", "function": {"name": "python"}}],
        )
        events = self._step_events(
            self._TOOL_PIECES,
            [[i] for i in range(len(self._TOOL_PIECES))],
            finish={"type": "stop"},
        )
        with patch.object(
            self.chat, "_k3_tool_history", wraps=self.chat._k3_tool_history
        ) as scan_history:
            frames = self._frames(self._stream(events, req))
        ids = [
            call["id"]
            for frame in frames
            for choice in frame["choices"]
            for call in choice["delta"].get("tool_calls") or []
            if call.get("id")
        ]
        self.assertEqual(ids, ["python_8", "python_9"])
        scan_history.assert_called_once()

    def test_tool_wire_usage_and_internal_content_with_buffered_markers(self):
        self.chat.tool_call_parser = "kimi_k3"
        req = self._req(
            tools=[{"type": "function", "function": {"name": "python"}}],
            stream_options={
                "include_internal_content": True,
                "include_usage": True,
                "continuous_usage_stats": True,
            },
        )
        pieces = [
            TOOLS_OPEN,
            '<|open|>call tool="python" index="1"<|sep|>',
            '<|open|>argument key="code" type="string"<|sep|>',
            "first",
            "second",
            "<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            TOOLS_CLOSE,
        ]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i - 100].encode()
        )
        events = []
        for i, piece in enumerate(pieces):
            event = self._event(
                text=piece,
                completion_tokens=i + 1,
                output_token_logprobs=[(-0.5, 100 + i, None)],
                output_token_logprobs_length=i + 1,
                finish={"type": "stop"} if i == len(pieces) - 1 else None,
            )
            event["output_ids"] = [100 + i]
            events.append(event)
        frames = self._frames(self._stream(events, req))
        fragments = []
        for frame in frames:
            if not frame["choices"]:
                continue
            self.assertIsNone(frame.get("usage"))
            choice = frame["choices"][0]
            delta = choice["delta"]
            self.assertNotIn("internal_content", delta)
            if delta.get("tool_calls"):
                self.assertTrue(choice["internal_content"][0]["token_ids"])
                self.assertEqual(choice["internal_content"][0]["logprobs"], [-0.5])
                call = delta["tool_calls"][0]
                if "id" in call:
                    self.assertEqual(call["id"], "python_0")
                    self.assertEqual(call["function"]["arguments"], "")
                    self.assertEqual(choice["internal_content"][0]["token_ids"], [101])
                else:
                    self.assertEqual(set(call), {"index", "function"})
                    self.assertEqual(set(call["function"]), {"arguments"})
                    fragment = call["function"]["arguments"]
                    expected_ids = {
                        "{": [101],
                        '"code": "': [102],
                        "first": [103],
                        "second": [104],
                        '"': [105],
                        "}": [106],
                    }
                    self.assertEqual(
                        choice["internal_content"][0]["token_ids"],
                        expected_ids[fragment],
                    )
                    fragments.append(fragment)
        self.assertEqual(json.loads("".join(fragments)), {"code": "firstsecond"})
        self.assertIn("first", fragments)
        self.assertIn("second", fragments)
        terminal = [
            f["choices"][0]
            for f in frames
            if f["choices"] and f["choices"][0]["finish_reason"]
        ][0]
        self.assertEqual(terminal["finish_reason"], "tool_calls")

    def test_nested_object_tool_argument_streams_with_provenance_and_logprobs(self):
        """Nested object arguments stream per token with exact token ID and logprob attribution."""
        self.chat.tool_call_parser = "kimi_k3"
        req = self._req(
            tools=[{"type": "function", "function": {"name": "CallMcpTool"}}],
            logprobs=True,
            stream_options={
                "include_internal_content": True,
                "include_usage": True,
            },
        )
        pieces = [
            TOOLS_OPEN,
            '<|open|>call tool="CallMcpTool" index="1"<|sep|>',
            '<|open|>argument key="server" type="string"<|sep|>',
            "user-nocode",
            "<|close|>argument<|sep|>",
            '<|open|>argument key="arguments" type="object"<|sep|>',
            '{"contents": "',
            "<!DOCTYPE html>\\n",
            "<html><body>hi</body></html>",
            '"}',
            "<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            TOOLS_CLOSE,
        ]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i - 200].encode()
        )
        events = [
            self._logprob_event(
                piece,
                [200 + i],
                completion_tokens=i + 1,
                finish={"type": "stop"} if i == len(pieces) - 1 else None,
            )
            for i, piece in enumerate(pieces)
        ]

        lp = lambda tid: -0.1 * (tid + 1)
        frames = self._frames(self._stream(events, req))
        arg_frames = []
        claimed_tokens = []
        for frame in frames:
            if not frame["choices"]:
                continue
            choice = frame["choices"][0]
            delta = choice["delta"]
            if choice.get("logprobs") and choice["logprobs"].get("content"):
                claimed_tokens.extend(
                    entry["token"] for entry in choice["logprobs"]["content"]
                )
            if delta.get("tool_calls"):
                call = delta["tool_calls"][0]
                internal = choice["internal_content"][0]
                if "id" in call:
                    self.assertEqual(call["function"]["arguments"], "")
                    self.assertEqual(internal["token_ids"], [201])
                    self.assertEqual(internal["logprobs"], [lp(201)])
                else:
                    arg_frames.append(
                        (
                            call["function"]["arguments"],
                            internal["token_ids"],
                            internal["logprobs"],
                        )
                    )

        self.assertEqual(
            arg_frames,
            [
                ("{", [201], [lp(201)]),
                ('"server": "', [202], [lp(202)]),
                ("user-nocode", [203], [lp(203)]),
                ('"', [204], [lp(204)]),
                (', "arguments": ', [205], [lp(205)]),
                ('{"contents": "', [206], [lp(206)]),
                ("<!DOCTYPE html>\\n", [207], [lp(207)]),
                ("<html><body>hi</body></html>", [208], [lp(208)]),
                ('"}', [209], [lp(209)]),
                ("}", [210, 211], [lp(210), lp(211)]),
            ],
        )
        self.assertEqual(
            json.loads("".join(fragment for fragment, _, _ in arg_frames)),
            {
                "server": "user-nocode",
                "arguments": {
                    "contents": "<!DOCTYPE html>\n<html><body>hi</body></html>"
                },
            },
        )
        self.assertEqual(claimed_tokens, [f"t{200 + i}" for i in range(len(pieces))])
        self._assert_no_logprobs_only_frame(frames)
        terminal = [
            f["choices"][0]
            for f in frames
            if f["choices"] and f["choices"][0]["finish_reason"]
        ][0]
        self.assertEqual(terminal["finish_reason"], "tool_calls")

    def test_one_engine_batch_has_separate_reasoning_and_content_token_ids(self):
        self.chat.reasoning_parser = "kimi_k3"
        self.template_manager.force_reasoning = True
        pieces = [
            "thought",
            "<|close|>think<|sep|>",
            "<|open|>response<|sep|>",
            "answer",
        ]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i].encode()
        )
        event = self._event(
            text="".join(pieces), finish={"type": "stop"}, completion_tokens=4
        )
        event["output_ids"] = list(range(4))
        req = self._req(stream_options={"include_internal_content": True})
        frames = self._frames(self._stream([event], req))
        increments = [
            c
            for f in frames
            for c in f.get("choices", [])
            if c["delta"].get("content") or c["delta"].get("reasoning_content")
        ]
        self.assertEqual(len(increments), 2)
        # These events carry no output_token_logprobs.
        self.assertEqual(
            increments[0]["internal_content"],
            [{"token_ids": [0], "logprobs": [-9999.0]}],
        )
        self.assertEqual(
            increments[1]["internal_content"],
            [{"token_ids": [3], "logprobs": [-9999.0]}],
        )

    def test_reclassified_reasoning_keeps_original_token_ids(self):
        self.chat.reasoning_parser = "kimi_k3"
        self.template_manager.force_reasoning = True
        pieces = ["answer", "<|close|>response<|sep|>"]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i].encode()
        )
        events = []
        for i, text in enumerate(pieces):
            event = self._event(
                text=text,
                completion_tokens=i + 1,
                # Keep the two steps separate even when the score is missing.
                output_token_logprobs=[(None, i, None)],
                output_token_logprobs_length=i + 1,
                finish={"type": "stop"} if i == 1 else None,
            )
            event["output_ids"] = [i]
            events.append(event)
        req = self._req(
            stream_options={"include_internal_content": True},
            chat_template_kwargs={"force_nonempty_content": True},
        )
        frames = self._frames(self._stream(events, req))
        increments = [
            c
            for f in frames
            for c in f.get("choices", [])
            if c["delta"].get("content") or c["delta"].get("reasoning_content")
        ]
        self.assertEqual(len(increments), 2)
        self.assertEqual(increments[0]["delta"]["reasoning_content"], "answer")
        self.assertEqual(increments[1]["delta"]["content"], "answer")
        for choice in increments:
            self.assertEqual(
                choice["internal_content"],
                [{"token_ids": [0], "logprobs": [-9999.0]}],
            )

    def test_late_logprobs_keep_the_held_tokens_in_generation_order(self):
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = {
            101: b"first",
            102: b"second",
        }.__getitem__
        first = self._event(text="first", completion_tokens=1)
        first["output_ids"] = [101]
        second = self._event(
            text="second",
            completion_tokens=2,
            finish={"type": "stop"},
            output_token_logprobs=[(-0.5, 101, None), (-1.25, 102, None)],
            output_token_logprobs_length=2,
            output_token_logprobs_segments=[[0, 2]],
        )
        second["output_ids"] = [102]
        req = self._req(stream_options={"include_internal_content": True})
        frames = self._frames(self._stream([first, second], req))
        (increment,) = [
            choice
            for frame in frames
            for choice in frame["choices"]
            if choice["delta"].get("content")
        ]
        self.assertEqual(increment["delta"]["content"], "firstsecond")
        self.assertEqual(
            increment["internal_content"],
            [{"token_ids": [101, 102], "logprobs": [-0.5, -1.25]}],
        )

    def test_truncated_tool_header_does_not_synthesize_arguments(self):
        self.chat.tool_call_parser = "kimi_k3"
        req = self._req(tools=[{"type": "function", "function": {"name": "python"}}])
        text = TOOLS_OPEN + '<|open|>call tool="python" index="1"<|sep|>'
        frames = self._frames(
            self._stream([self._event(text=text, finish={"type": "length"})], req)
        )
        args = "".join(
            call["function"]["arguments"]
            for f in frames
            for choice in f["choices"]
            for call in choice["delta"].get("tool_calls", [])
        )
        self.assertEqual(args, "{")
        terminal = [
            f["choices"][0]
            for f in frames
            if f["choices"] and f["choices"][0]["finish_reason"]
        ][0]
        self.assertEqual(terminal["finish_reason"], "length")

    def test_internal_content_logprobs_pair_with_their_token_ids(self):
        """Every internal_content entry carries logprobs as long as its
        token_ids: each the sampled token's selected logprob, or -9999.0 (never
        0.0) where it is missing or was sampled for another token. Without
        logprobs=true, choices[].logprobs stays null."""
        pieces = ["Hello", " big", " world"]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i].encode()
        )
        first = self._event(
            text="Hello",
            completion_tokens=1,
            output_token_logprobs=[(-0.25, 0, None)],
            output_token_logprobs_length=1,
        )
        first["output_ids"] = [0]
        second = self._event(
            text=" big world",
            completion_tokens=3,
            finish={"type": "stop"},
            output_token_logprobs=[(-0.5, 1, None), (-1.5, 99, None)],
            output_token_logprobs_length=3,
        )
        second["output_ids"] = [1, 2]
        req = self._req(stream_options={"include_internal_content": True})
        frames = self._frames(self._stream([first, second], req))
        increments = [
            c for f in frames for c in f["choices"] if c["delta"].get("content")
        ]
        self.assertEqual(
            [c["internal_content"] for c in increments],
            [
                [{"token_ids": [0], "logprobs": [-0.25]}],
                [{"token_ids": [1, 2], "logprobs": [-0.5, -9999.0]}],
            ],
        )
        for f in frames:
            for c in f["choices"]:
                self.assertNotIn("logprobs", c)

    def test_internal_content_logprobs_from_cumulative_events(self):
        """Non-incremental events carry the cumulative id and logprob lists --
        one live reference each, repeated by backlog coalescing -- and each
        frame still pairs its ids with their own positions' logprobs."""
        enter_override(
            self,
            get_context().override_server_args(incremental_streaming_output=False),
        )
        pieces = ["Hello", " world"]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i].encode()
        )
        logprobs = [(-0.25, 0, None), (-0.75, 1, None)]
        first = self._event(
            text="Hello",
            completion_tokens=1,
            output_token_logprobs=logprobs[:1],
            output_token_logprobs_length=1,
        )
        first["output_ids"] = [0]
        second = self._event(
            text="Hello world",
            completion_tokens=2,
            finish={"type": "stop"},
            output_token_logprobs=logprobs + logprobs,
            output_token_logprobs_length=2,
        )
        second["output_ids"] = [0, 1, 0, 1]
        req = self._req(stream_options={"include_internal_content": True})
        frames = self._frames(self._stream([first, second], req))
        increments = [
            c for f in frames for c in f["choices"] if c["delta"].get("content")
        ]
        self.assertEqual(
            [(c["delta"]["content"], c["internal_content"]) for c in increments],
            [
                ("Hello", [{"token_ids": [0], "logprobs": [-0.25]}]),
                (" world", [{"token_ids": [1], "logprobs": [-0.75]}]),
            ],
        )

    def test_internal_token_ids_slice_a_growing_live_list_by_position(self):
        """A non-incremental event hands over the live output_ids list, which
        can already hold later tokens when this event's ids are sliced (it
        grows while the role frame is yielded). Slicing by position keeps the
        ids this event's own; slicing the tail would take the next token."""
        enter_override(
            self,
            get_context().override_server_args(incremental_streaming_output=False),
        )
        pieces = ["Hello", " world"]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i].encode()
        )
        live_ids = [0, 1]
        live_logprobs = [(-0.25, 0, None), (-0.75, 1, None)]
        first = self._event(
            text="Hello",
            completion_tokens=1,
            output_token_logprobs=live_logprobs,
            output_token_logprobs_length=2,
        )
        first["output_ids"] = live_ids
        second = self._event(
            text="Hello world",
            completion_tokens=2,
            finish={"type": "stop"},
            output_token_logprobs=live_logprobs,
            output_token_logprobs_length=2,
        )
        second["output_ids"] = live_ids
        req = self._req(stream_options={"include_internal_content": True})
        frames = self._frames(self._stream([first, second], req))
        increments = [
            c for f in frames for c in f["choices"] if c["delta"].get("content")
        ]
        self.assertEqual(
            [(c["delta"]["content"], c["internal_content"]) for c in increments],
            [
                ("Hello", [{"token_ids": [0], "logprobs": [-0.25]}]),
                (" world", [{"token_ids": [1], "logprobs": [-0.75]}]),
            ],
        )
        self.assertNotIn(
            "server_interrupted",
            [c["finish_reason"] for f in frames for c in f["choices"]],
        )

    # ------------- P1.17 choices[].logprobs -------------
    def _logprob_event(self, text, token_ids, *, completion_tokens, top_k=0, **kw):
        """An incremental event whose tokens' logprobs are deltas, as the
        tokenizer manager slices them (with their positions); token text
        "t<id>"."""
        start = completion_tokens - len(token_ids)
        event = self._event(
            text=text,
            completion_tokens=completion_tokens,
            output_token_logprobs=[(-0.1 * (t + 1), t, f"t{t}") for t in token_ids],
            output_top_logprobs=[
                [(-0.5 - j, 1000 + j, f"alt{j}") for j in range(top_k)]
                for _ in token_ids
            ],
            output_token_logprobs_length=completion_tokens,
            output_ids_start=start,
            output_token_logprobs_segments=[[start, len(token_ids)]],
            output_top_logprobs_segments=[[start, len(token_ids)]],
            **kw,
        )
        event["output_ids"] = list(token_ids)
        return event

    @staticmethod
    def _is_end_frame(choice):
        return choice.get("finish_reason") is not None

    @staticmethod
    def _carries_content(choice):
        delta = choice["delta"]
        return any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls"))

    def _assert_no_logprobs_only_frame(self, frames):
        for f in frames:
            for c in f["choices"]:
                if c.get("logprobs") is not None:
                    self.assertTrue(
                        self._carries_content(c) or self._is_end_frame(c),
                        f"logprobs on a frame without content: {c}",
                    )

    def test_logprobs_follow_the_openai_shape_on_content_and_end_frames(self):
        """logprobs=true: the role-only first frame carries none; each content
        frame carries content[] entries with token / logprob / bytes /
        top_logprobs (top_logprobs=20 honored, each with token / logprob /
        bytes); a token whose text produced no frame (a stripped stop token)
        rides on the end frame -- never on a logprobs-only frame."""
        req = self._req(logprobs=True, top_logprobs=20)
        events = [
            self._logprob_event("Hello", [0], completion_tokens=1, top_k=20),
            self._logprob_event(" world", [1], completion_tokens=2, top_k=20),
            self._logprob_event(
                "", [2], completion_tokens=3, top_k=20, finish={"type": "stop"}
            ),
        ]
        frames = self._frames(self._stream(events, req))
        choices = [c for f in frames for c in f["choices"]]

        first = choices[0]
        self.assertEqual(first["delta"].get("role"), "assistant")
        self.assertNotIn("logprobs", first)

        content = [c for c in choices if c["delta"].get("content")]
        self.assertEqual([c["delta"]["content"] for c in content], ["Hello", " world"])
        for choice in content:
            entries = choice["logprobs"]["content"]
            self.assertEqual(len(entries), 1)
            for entry in entries:
                self.assertEqual(
                    set(entry), {"token", "logprob", "bytes", "top_logprobs"}
                )
                self.assertEqual(entry["bytes"], list(entry["token"].encode()))
                self.assertEqual(len(entry["top_logprobs"]), 20)
                for top in entry["top_logprobs"]:
                    self.assertEqual(set(top), {"token", "logprob", "bytes"})
                    self.assertEqual(top["bytes"], list(top["token"].encode()))

        end = [c for c in choices if self._is_end_frame(c)]
        self.assertEqual(len(end), 1)
        self.assertEqual([e["token"] for e in end[0]["logprobs"]["content"]], ["t2"])
        self._assert_no_logprobs_only_frame(frames)

    def test_end_frame_carries_an_empty_logprobs_object_when_nothing_is_left(self):
        req = self._req(logprobs=True)
        events = [
            self._logprob_event("Hello", [0], completion_tokens=1),
            self._logprob_event(
                " world", [1], completion_tokens=2, finish={"type": "stop"}
            ),
        ]
        frames = self._frames(self._stream(events, req))
        end = [c for f in frames for c in f["choices"] if self._is_end_frame(c)]
        self.assertEqual(len(end), 1)
        self.assertEqual(end[0]["logprobs"], {"content": []})

    def test_tool_stream_logprobs_ride_on_frames_with_content(self):
        """Through the tool parser no frame carries logprobs alone: steps that
        emit nothing hand theirs to the next frame (the tool-call slot opener
        here) or the end frame, so every token's logprob arrives exactly once
        and in order."""
        self.chat.tool_call_parser = "kimi_k3"
        req = self._req(
            tools=[{"type": "function", "function": {"name": "python"}}],
            logprobs=True,
        )
        pieces = [
            TOOLS_OPEN,
            '<|open|>call tool="python" index="1"<|sep|>',
            '<|open|>argument key="code" type="string"<|sep|>',
            "first",
            "second",
            "<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            TOOLS_CLOSE,
        ]
        events = [
            self._logprob_event(
                piece,
                [i],
                completion_tokens=i + 1,
                finish={"type": "stop"} if i == len(pieces) - 1 else None,
            )
            for i, piece in enumerate(pieces)
        ]
        frames = self._frames(self._stream(events, req))
        choices = [c for f in frames for c in f["choices"]]
        self._assert_no_logprobs_only_frame(frames)
        delivered = [
            entry["token"]
            for c in choices
            if c.get("logprobs") is not None
            for entry in c["logprobs"]["content"]
        ]
        self.assertEqual(delivered, [f"t{i}" for i in range(len(pieces))])
        tool_frames = [c for c in choices if c["delta"].get("tool_calls")]
        self.assertTrue(tool_frames)
        self.assertIsNotNone(tool_frames[0].get("logprobs"))
        end = [c for c in choices if self._is_end_frame(c)]
        self.assertEqual(end[0]["finish_reason"], "tool_calls")
        self.assertIsNotNone(end[0].get("logprobs"))

    def test_no_frame_carries_logprobs_unless_requested(self):
        req = self._req()
        events = [
            self._logprob_event("Hello", [0], completion_tokens=1),
            self._logprob_event("", [1], completion_tokens=2, finish={"type": "stop"}),
        ]
        frames = self._frames(self._stream(events, req))
        for f in frames:
            for c in f["choices"]:
                self.assertNotIn("logprobs", c)

    _TOOL_PIECES = [
        TOOLS_OPEN,
        '<|open|>call tool="python" index="1"<|sep|>',
        '<|open|>argument key="code" type="string"<|sep|>',
        "first",
        "<|close|>argument<|sep|>",
        "<|close|>call<|sep|>",
        '<|open|>call tool="python" index="2"<|sep|>',
        '<|open|>argument key="code" type="string"<|sep|>',
        "second",
        "<|close|>argument<|sep|>",
        "<|close|>call<|sep|>",
        TOOLS_CLOSE,
    ]

    def _step_events(self, pieces, steps, *, finish=None):
        """One logprob event per step; ``steps`` lists each step's token ids
        (ids index ``pieces``). The last step carries ``finish``. A stop token
        stripped from the text still has real (non-empty) bytes."""
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i].encode() or b"<eos>"
        )
        events = []
        for n, ids in enumerate(steps):
            events.append(
                self._logprob_event(
                    "".join(pieces[i] for i in ids),
                    ids,
                    completion_tokens=ids[-1] + 1 if ids else 0,
                    finish=finish if n == len(steps) - 1 else None,
                )
            )
        return events

    def _assert_k3_logprobs_frames(self, frames, expected_tokens):
        """K3 with logprobs: every content and end frame carries an object,
        every other frame omits the key, mid frames keep finish_reason null,
        and each token's entry arrives once and in order."""
        delivered = []
        for f in frames:
            for c in f["choices"]:
                if not self._is_end_frame(c):
                    self.assertIn("finish_reason", c)
                    self.assertIsNone(c["finish_reason"])
                if self._carries_content(c) or self._is_end_frame(c):
                    self.assertIsInstance(c["logprobs"]["content"], list, c)
                    for entry in c["logprobs"]["content"]:
                        self.assertEqual(
                            set(entry), {"token", "logprob", "bytes", "top_logprobs"}
                        )
                        delivered.append(entry["token"])
                else:
                    self.assertNotIn("logprobs", c)
        self.assertEqual(delivered, expected_tokens)

    def test_reasoning_and_content_in_one_step_each_carry_a_logprobs_object(self):
        """Each frame carries the entries up to its last token: the channel
        markers between reasoning and content ride on the content frame, the
        stripped stop token on the end frame."""
        self.chat.reasoning_parser = "kimi_k3"
        self.template_manager.force_reasoning = True
        pieces = ["thought", "<|close|>think<|sep|>", "<|open|>response<|sep|>"]
        pieces += ["answer", ""]
        req = self._req(logprobs=True)
        events = self._step_events(pieces, [[0, 1, 2, 3], [4]], finish={"type": "stop"})
        frames = self._frames(self._stream(events, req))
        choices = [c for f in frames for c in f["choices"]]
        reasoning = [c for c in choices if c["delta"].get("reasoning_content")]
        content = [c for c in choices if c["delta"].get("content")]
        self.assertTrue(reasoning and content)
        self.assertEqual(
            [e["token"] for e in reasoning[0]["logprobs"]["content"]], ["t0"]
        )
        self.assertEqual(
            [e["token"] for e in content[0]["logprobs"]["content"]],
            ["t1", "t2", "t3"],
        )
        end = [c for c in choices if self._is_end_frame(c)]
        self.assertEqual([e["token"] for e in end[-1]["logprobs"]["content"]], ["t4"])
        self._assert_k3_logprobs_frames(frames, [f"t{i}" for i in range(5)])

    def test_literal_think_close_logprobs_stay_with_content(self):
        """A literal close after reasoning must not defer its scores to the next frame."""
        self.chat.reasoning_parser = "kimi_k3"
        self.template_manager.force_reasoning = True
        for thought in (["plan"], []):
            with self.subTest(thought=thought):
                req = self._req(logprobs=True)
                pieces = thought + [THINK_CLOSE, RESPONSE_OPEN, THINK_CLOSE, " done"]
                literal = len(pieces) - 2
                steps = [list(range(literal)), [literal], [literal + 1]]
                events = self._step_events(pieces, steps, finish={"type": "stop"})
                frames = self._frames(self._stream(events, req))
                choices = [c for f in frames for c in f["choices"]]
                self.assertTrue(all("internal_content" not in c for c in choices))
                self.assertEqual(
                    sum(c["delta"].get("reasoning_content") == "" for c in choices),
                    int(bool(thought)),
                )
                content = [c for c in choices if c["delta"].get("content")]
                self.assertEqual(
                    [c["delta"]["content"] for c in content], [THINK_CLOSE, " done"]
                )
                self.assertEqual(
                    [e["token"] for e in content[0]["logprobs"]["content"]],
                    [f"t{i}" for i in range(len(thought), literal + 1)],
                )
                self.assertEqual(
                    [e["token"] for e in content[1]["logprobs"]["content"]],
                    [f"t{literal + 1}"],
                )
                self._assert_k3_logprobs_frames(
                    frames, [f"t{i}" for i in range(len(pieces))]
                )

    def test_every_tool_frame_carries_a_logprobs_object_under_each_switch(self):
        """A tool slot and its arguments from one step, and two calls, through
        the Pydantic tool frames: with logprobs every tool frame carries an
        object (the argument continuation and the second call included) and
        entries arrive once; without it no frame has the key, also when only
        include_internal_content is on."""
        self.chat.tool_call_parser = "kimi_k3"
        pieces = self._TOOL_PIECES + [""]
        steps = [[0, 1, 2, 3], [4, 5], [6, 7, 8, 9, 10], [11], [12]]
        tools = [{"type": "function", "function": {"name": "python"}}]
        switches = {
            "logprobs": dict(logprobs=True),
            "internal": dict(stream_options={"include_internal_content": True}),
            "both": dict(
                logprobs=True, stream_options={"include_internal_content": True}
            ),
        }
        for name, kw in switches.items():
            with self.subTest(switches=name):
                req = self._req(tools=tools, **kw)
                events = self._step_events(pieces, steps, finish={"type": "stop"})
                frames = self._frames(self._stream(events, req))
                choices = [c for f in frames for c in f["choices"]]
                tool_frames = [c for c in choices if c["delta"].get("tool_calls")]
                call_indexes = {
                    t["index"] for c in tool_frames for t in c["delta"]["tool_calls"]
                }
                self.assertEqual(len(call_indexes), 2)
                self.assertGreater(len(tool_frames), 2)
                end = [c for c in choices if self._is_end_frame(c)]
                self.assertEqual(end[-1]["finish_reason"], "tool_calls")
                if "logprobs" in kw:
                    self._assert_k3_logprobs_frames(
                        frames, [f"t{i}" for i in range(len(pieces))]
                    )
                else:
                    for c in choices:
                        self.assertNotIn("logprobs", c)
                if "stream_options" in kw:
                    for c in tool_frames:
                        self.assertTrue(c["internal_content"][0]["token_ids"])

    def test_interrupted_end_frames_carry_a_logprobs_object(self):
        req = self._req(logprobs=True)
        with self.subTest(end="status-code abort"):
            events = [
                self._logprob_event("Hello", [0], completion_tokens=1),
                self._event(
                    text="",
                    completion_tokens=1,
                    output_token_logprobs_length=1,
                    finish={
                        "type": "abort",
                        "status_code": HTTPStatus.INTERNAL_SERVER_ERROR,
                        "message": "engine died",
                    },
                ),
            ]
            events[1]["output_ids"] = []
            frames = self._frames(self._stream(events, req))
            end = [c for f in frames for c in f["choices"] if self._is_end_frame(c)]
            self.assertEqual(end[-1]["finish_reason"], "server_interrupted")
            self.assertIsInstance(end[-1]["logprobs"]["content"], list)
        with self.subTest(end="exception"):

            async def _gen():
                yield self._logprob_event("Hello", [0], completion_tokens=1)
                raise RuntimeError("engine died")

            self.tm.generate_request = Mock(return_value=_gen())

            async def _run():
                return [
                    chunk
                    async for chunk in self.chat._generate_chat_stream(
                        Mock(),
                        req,
                        self.fastapi_request,
                        wire=self.chat.chat_wire.new_response(req, created=1),
                    )
                ]

            frames = self._frames(get_or_create_event_loop().run_until_complete(_run()))
            self.assertEqual(
                frames[-1]["choices"][0]["finish_reason"], "server_interrupted"
            )
            self.assertIsInstance(frames[-1]["choices"][0]["logprobs"]["content"], list)

    def test_incremental_short_logprob_list_never_shifts_onto_a_repeated_id(self):
        """An incremental event with two equal ids and one entry: the entry
        belongs to the first position. Right alignment put it on the second,
        and the id check could not tell."""
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: b"x"
        event = self._event(
            text="xx",
            completion_tokens=2,
            finish={"type": "stop"},
            output_token_logprobs=[(-0.3, 5, None)],
            output_token_logprobs_length=1,
        )
        event["output_ids"] = [5, 5]
        req = self._req(stream_options={"include_internal_content": True})
        frames = self._frames(self._stream([event], req))
        increments = [
            c for f in frames for c in f["choices"] if c["delta"].get("content")
        ]
        self.assertEqual(
            increments[0]["internal_content"],
            [{"token_ids": [5, 5], "logprobs": [-0.3, -9999.0]}],
        )

    def test_incremental_coalesced_abort_reads_positions_and_sends_entries_once(self):
        """A coalesced incremental abort event as the tokenizer manager builds
        it: a delta for positions 2 and 3, then the abort, which carries only
        what is still unsent (nothing here). Entries pair with ids by the
        stated positions and the standard entries go out once."""
        pieces = ["a", "b", "c", "d"]
        full = [(-0.1 * (t + 1), t, f"t{t}") for t in range(4)]
        first = self._logprob_event("ab", [0, 1], completion_tokens=2)
        abort = self._event(
            text="cd",
            completion_tokens=4,
            output_token_logprobs=full[2:],
            output_top_logprobs=[[] for _ in full[2:]],
            output_token_logprobs_length=4,
            output_ids_start=2,
            output_token_logprobs_segments=[[2, 2], [4, 0]],
            output_top_logprobs_segments=[[2, 2], [4, 0]],
            finish={"type": "abort"},
        )
        abort["output_ids"] = [2, 3]
        self.tm.tokenizer.model.decode_single_token_bytes.side_effect = lambda i: (
            pieces[i].encode()
        )
        req = self._req(
            logprobs=True, stream_options={"include_internal_content": True}
        )
        frames = self._frames(self._stream([first, abort], req))
        increments = [
            c for f in frames for c in f["choices"] if self._carries_content(c)
        ]
        self.assertEqual(
            [[e["token"] for e in c["logprobs"]["content"]] for c in increments],
            [["t0", "t1"], ["t2", "t3"]],
        )
        self.assertEqual(
            [c["internal_content"] for c in increments],
            [
                [{"token_ids": [0, 1], "logprobs": [full[0][0], full[1][0]]}],
                [{"token_ids": [2, 3], "logprobs": [full[2][0], full[3][0]]}],
            ],
        )

    def test_internal_content_is_ignored_outside_k3(self):
        _use_chat_encoding(self.chat, None)
        req = self._req(stream_options={"include_internal_content": True})
        adapted, _ = self.chat._convert_to_internal_request(
            req.model_copy(update={"input_ids": [101]}), self.fastapi_request
        )
        self.assertFalse(adapted.return_logprob)
        self.assertTrue(adapted.return_text_in_logprobs)
        chunks = self._stream(
            [self._event(text="hi", finish={"type": "stop", "matched": None})], req
        )
        self.assertFalse([c for c in chunks if "internal_content" in c])

    def test_anthropic_stream_errors_keep_their_stock_shape(self):
        from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
        from sglang.srt.entrypoints.anthropic.serving import AnthropicServing

        cases = {
            "overloaded_error": [
                self._event(text="partial"),
                self._event(
                    text="",
                    finish={
                        "type": "abort",
                        "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                        "message": "oom",
                    },
                ),
            ],
            "invalid_request_error": [
                self._event(
                    text="",
                    finish={
                        "type": "abort",
                        "status_code": HTTPStatus.BAD_REQUEST,
                        "message": "too long",
                    },
                )
            ],
        }
        anthropic_request = AnthropicMessagesRequest(
            model="kimi-k3", max_tokens=16, messages=[{"role": "user", "content": "hi"}]
        )
        for error_type, events in cases.items():
            with self.subTest(error_type=error_type):
                self._engine(events)

                async def _run():
                    return [
                        frame
                        async for frame in AnthropicServing(
                            self.chat
                        )._generate_anthropic_stream(
                            Mock(), self._req(), anthropic_request, self.fastapi_request
                        )
                    ]

                frames = get_or_create_event_loop().run_until_complete(_run())
                self.assertIn(f'"type":"{error_type}"', "".join(frames))

    def test_anthropic_response_ignores_the_usage_headers(self):
        from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
        from sglang.srt.entrypoints.anthropic.serving import AnthropicServing

        req = self._req(stream=False)
        self.chat._convert_to_internal_request = Mock(return_value=(Mock(), req))
        anthropic_request = AnthropicMessagesRequest(
            model="kimi-k3", max_tokens=16, messages=[{"role": "user", "content": "hi"}]
        )
        done = self._event(finish={"type": "stop", "matched": None}, weight_version="v")
        with envs.SGLANG_USAGE_HEADER_PREFIX.override("X-Test-Usage"):
            self._engine([done])
            openai = get_or_create_event_loop().run_until_complete(
                self.chat._handle_non_streaming_request(Mock(), req, None)
            )
            self._engine([done])
            anthropic = get_or_create_event_loop().run_until_complete(
                AnthropicServing(self.chat)._handle_non_streaming(
                    req, anthropic_request, None
                )
            )
        self.assertEqual(openai._response_headers["X-Test-Usage-Prompt-Tokens"], "7")
        self.assertEqual(anthropic.status_code, 200)
        self.assertEqual(json.loads(bytes(anthropic.body))["type"], "message")

    def test_internal_content_absent_unless_requested(self):
        req = self._req(tools=[{"type": "function", "function": {"name": "w"}}])
        frames = self._frames(
            self._stream([self._event(finish={"type": "stop", "matched": None})], req)
        )
        for f in frames:
            if f["choices"]:
                self.assertNotIn("internal_content", f["choices"][0]["delta"])
                self.assertNotIn("internal_content", f["choices"][0])

    # ------------- include_usage override -------------
    def test_explicit_include_usage_false_beats_the_server_default(self):
        """A client must be able to suppress the summary frame even when
        --stream-response-default-include-usage is on."""
        from sglang.srt.entrypoints.openai.protocol import StreamOptions
        from sglang.srt.entrypoints.openai.utils import should_include_usage

        self.assertEqual(
            should_include_usage(StreamOptions(include_usage=False), True)[0], False
        )
        # Unset still defers to the server default, in both directions.
        self.assertEqual(should_include_usage(StreamOptions(), True)[0], True)
        self.assertEqual(should_include_usage(StreamOptions(), False)[0], False)
        self.assertEqual(
            should_include_usage(StreamOptions(include_usage=True), False)[0], True
        )

    def test_no_summary_frame_by_default(self):
        req = self._req()
        frames = self._frames(
            self._stream([self._event(finish={"type": "stop", "matched": None})], req)
        )
        self.assertFalse([f for f in frames if f["choices"] == []])

    # ------------- top_logprobs length -------------
    def test_top_logprobs_keeps_ids_that_decode_to_the_same_text(self):
        """Top_logprobs length must equal the requested top_logprobs.
        Keying the top-N by token TEXT collapsed distinct ids that decode
        identically, returning a short list."""
        content = self._event(
            output_token_logprobs=[(-0.1, 1, "a")],
            output_top_logprobs=[[(-0.1, 1, "a"), (-0.9, 2, "a")]],
            output_token_logprobs_length=1,
        )
        result = self.chat._process_streaming_logprobs(content, 0, 1)
        self.assertEqual(len(result.content), 1)
        top = result.content[0].top_logprobs
        self.assertEqual(len(top), 2, f"top-N collapsed: {top}")
        self.assertEqual([t.logprob for t in top], [-0.1, -0.9])
        for entry in top:
            self.assertEqual(bytes(entry.bytes), entry.token.encode("utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
