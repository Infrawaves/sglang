import argparse
import asyncio
import functools
import sys
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import meteorjson
import pytest
from fastapi.responses import StreamingResponse
from openai.types.responses import (
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)
from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall
from openai_harmony import Author, Conversation, Message, Role, ToolNamespaceConfig
from pydantic import ValidationError
from transformers.utils.chat_template_utils import _compile_jinja_template
from utils import (
    MockTemplateManager,
    MockTokenizerManager,
    StreamFixture,
    collect_stream_events,
    engine_chunk,
    event_payloads,
    make_serving,
)
from xgrammar import Grammar, GrammarCompiler, GrammarMatcher, TokenizerInfo
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.entrypoints.context import (
    HarmonyContext,
    SimpleContext,
    StreamingHarmonyContext,
)
from sglang.srt.entrypoints.harmony_utils import get_encoding, parse_remaining_state
from sglang.srt.entrypoints.openai import encoding_dsv32, serving_ergo
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionMessageGenericParam,
    ChatCompletionRequest,
    MessageProcessingResult,
    RequestResponseMetadata,
    ResponsesRequest,
    ResponsesResponse,
)
from sglang.srt.entrypoints.openai.serving_responses import (
    OpenAIServingResponses,
    _build_output_text_logprobs,
    _MediaInputValidationError,
)
from sglang.srt.environ import ToolStrictLevel, envs
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.function_call.kimik3_format import (
    RESPONSE_CLOSE,
    THINK_CLOSE,
    TOOLS_CLOSE,
    TOOLS_OPEN,
)
from sglang.srt.parser.jinja_template_utils import (
    detect_jinja_template_content_format,
    process_content_for_template_format,
)
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.parser.response_template import ResponseTemplateReasoningDetector
from sglang.srt.parser.template_detection import ReasoningToggleConfig
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_serving,
    publish,
    reset_context,
)
from sglang.srt.sampling.sampling_params import (
    REQUEST_REASONING_END_TOKEN_IDS_KEY,
    get_request_reasoning_in_grammar,
    get_request_tool_calls_start,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.json_response import ORJSONResponse
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kimi_k3_tool_schema_utils import (
    patch_passthrough_walle_if_uninstalled,
)
from sglang.test.test_utils import CustomTestCase, enter_override

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


class RequestChatTemplateTrustTestCase(CustomTestCase):
    def test_request_chat_template_needs_trust(self):
        reset_context()
        self.addCleanup(reset_context)
        request = ResponsesRequest(
            model="x",
            input="hi",
            store=False,
            chat_template_kwargs={"chat_template": "{{ messages }}"},
        )
        response = asyncio.run(make_serving().create_responses(request))
        self.assertEqual(response.status_code, 400)
        error = meteorjson.loads(response.body)["error"]
        self.assertIn("--trust-request-chat-template", error["message"])
        self.assertEqual(error["param"], "chat_template_kwargs")


class InputMessageConstructionTestCase(CustomTestCase):
    @staticmethod
    def _history_call(arguments, **extra):
        return {
            "type": "function_call",
            "call_id": "call_weather",
            "name": "weather",
            "arguments": arguments,
            **extra,
        }

    def test_fresh_invalid_function_arguments_return_input_error(self):
        for arguments in (
            '{"city": "Beij',
            "[]",
            '"city"',
            "1",
            "true",
            "null",
            [],
            1,
            False,
        ):
            for stream, use_harmony in ((False, False), (True, False), (False, True)):
                with self.subTest(
                    arguments=arguments, stream=stream, use_harmony=use_harmony
                ):
                    serving = make_serving()
                    serving.use_harmony = use_harmony
                    status = (
                        {} if isinstance(arguments, str) else {"status": "incomplete"}
                    )
                    request = ResponsesRequest(
                        model="x",
                        input=[
                            {"role": "user", "content": "weather?"},
                            self._history_call(arguments, **status),
                        ],
                        stream=stream,
                        store=False,
                    )
                    response = asyncio.run(serving.create_responses(request))
                    self.assertIsInstance(response, ORJSONResponse)
                    self.assertEqual(response.status_code, 400)
                    error = meteorjson.loads(response.body)["error"]
                    self.assertEqual(error["type"], "invalid_request_error")
                    self.assertEqual(error["param"], "input")
                    self.assertEqual(
                        error["message"],
                        "input[1] (call_id='call_weather'): function_call "
                        "arguments must be a valid JSON object",
                    )
                    serving.tokenizer_manager.generate_request.assert_not_called()

    def test_accepted_function_arguments_reach_rendering(self):
        class Rendered(Exception):
            pass

        for arguments, extra, expected in (
            ('{ "city": "Beijing" }', {}, '{ "city": "Beijing" }'),
            ("{}", {}, "{}"),
            ("", {}, "{}"),
            ("  ", {}, "{}"),
            (None, {}, "{}"),
            ({"city": "Beijing"}, {}, '{"city":"Beijing"}'),
            # A truncated call this server emitted, echoed back by a stateless client.
            ('{"city": "Beij', {"status": "incomplete"}, "{}"),
            ('{"city": "Beij', {"status": "in_progress"}, "{}"),
        ):
            for use_harmony in (False, True):
                with self.subTest(arguments=arguments, use_harmony=use_harmony):
                    serving = make_serving()
                    serving.use_harmony = use_harmony
                    request = ResponsesRequest(
                        model="x",
                        input=[self._history_call(arguments, **extra)],
                        store=False,
                    )
                    target = (
                        "_make_request_with_harmony" if use_harmony else "_make_request"
                    )
                    with patch.object(serving, target, side_effect=Rendered):
                        with self.assertRaises(Rendered):
                            asyncio.run(serving.create_responses(request))
                    if not use_harmony:
                        messages = serving._construct_input_messages(request)
                        self.assertEqual(
                            messages[0]["tool_calls"][0]["function"]["arguments"],
                            expected,
                        )

    def test_harmony_truncated_call_echo_reaches_rendering(self):
        class Rendered(Exception):
            pass

        parser = Mock(
            current_content='{"city": "Beij',
            current_role=Role.ASSISTANT,
            current_recipient="functions.weather",
            current_channel="commentary",
        )
        (item,) = parse_remaining_state(parser)
        serving = make_serving()
        serving.use_harmony = True
        request = ResponsesRequest(model="x", input=[item.model_dump()], store=False)
        with patch.object(serving, "_make_request_with_harmony", side_effect=Rendered):
            with self.assertRaises(Rendered):
                asyncio.run(serving.create_responses(request))

    def test_harmony_malformed_call_is_marked_incomplete(self):
        for arguments, status in (('{"city": "Beij', "incomplete"), ("{}", None)):
            with self.subTest(arguments=arguments):
                message = (
                    Message.from_role_and_content(Role.ASSISTANT, arguments)
                    .with_channel("commentary")
                    .with_recipient("functions.weather")
                )
                context = Mock(
                    messages=[message],
                    num_init_messages=0,
                    parser=Mock(current_content=""),
                )
                (item,) = make_serving()._make_response_output_items_with_harmony(
                    context
                )
                self.assertEqual(item.status, status)

    @staticmethod
    def _streamed_calls(parser, text, finish, tools):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = parser
        request = ResponsesRequest(
            model="x", input="weather?", tools=tools, stream=True, store=False
        )
        last = engine_chunk(text, finish=True)
        last["meta_info"]["finish_reason"] = {"type": finish}
        events = StreamFixture(serving, request).run_seq(
            [engine_chunk(text[: len(text) // 2]), last]
        )
        calls = [
            payload["item"]
            for kind, payload in events
            if kind == "response.output_item.done"
            and payload["item"]["type"] == "function_call"
        ]
        return serving, calls

    def test_streamed_malformed_call_echo_reaches_rendering(self):
        class Rendered(Exception):
            pass

        text = (
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.weather:0"
            '<|tool_call_argument_begin|>{"city": "Beij'
        )
        tools = [{"type": "function", "name": "weather"}]
        # Cut off by the token limit, or malformed JSON the model ended normally.
        for finish in ("length", "stop"):
            with self.subTest(finish=finish):
                serving, (call,) = self._streamed_calls("kimi_k2", text, finish, tools)
                self.assertEqual(call["arguments"], '{"city": "Beij')
                self.assertEqual(call["status"], "incomplete")

                # A stateless client replays the streamed call with its result.
                replay = ResponsesRequest(
                    model="x",
                    input=[
                        {"role": "user", "content": "weather?"},
                        call,
                        {
                            "type": "function_call_output",
                            "call_id": call["call_id"],
                            "output": "Error: arguments are not valid JSON",
                        },
                    ],
                    tools=tools,
                    store=False,
                )
                with patch.object(serving, "_make_request", side_effect=Rendered):
                    with self.assertRaises(Rendered):
                        asyncio.run(serving.create_responses(replay))

    def test_streamed_finished_call_stays_completed_when_next_is_cut_off(self):
        # The parser still holds the second call when the token limit hits.
        text = (
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.weather:0"
            '<|tool_call_argument_begin|>{"city": "Paris"}<|tool_call_end|>'
            "<|tool_call_begin|>functions.weather:1"
        )
        tools = [{"type": "function", "name": "weather"}]
        _, (call,) = self._streamed_calls("kimi_k2", text, "length", tools)
        self.assertEqual(call["arguments"], '{"city": "Paris"}')
        self.assertEqual(call["status"], "completed")

    def test_streamed_call_closed_before_length_stays_completed(self):
        text = (
            '<|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|>'
            '<|open|>argument key="city" type="string"<|sep|>Beijing'
            "<|close|>argument<|sep|><|close|>call<|sep|>"
        )
        tools = [{"type": "function", "name": "weather"}]
        _, (call,) = self._streamed_calls("kimi_k3", text, "length", tools)
        self.assertEqual(call["arguments"], '{"city": "Beijing"}')
        self.assertEqual(call["status"], "completed")

    def test_stored_invalid_arguments_keep_legacy_fallback(self):
        class Rendered(Exception):
            pass

        for arguments in ('{"city": "Beij', "[]", "null", [], False):
            with self.subTest(arguments=arguments):
                serving = make_serving()
                serving.enable_response_store = True
                serving.response_store["resp_prev"] = Mock(id="resp_prev", output=[])
                serving.msg_store["resp_prev"] = [self._history_call(arguments)]
                request = ResponsesRequest(
                    model="x", previous_response_id="resp_prev", input="continue"
                )
                with patch.object(serving, "_make_request", side_effect=Rendered):
                    with self.assertRaises(Rendered):
                        asyncio.run(serving.create_responses(request))
                messages = serving._construct_input_messages(request)
                self.assertEqual(
                    messages[0]["tool_calls"][0]["function"]["arguments"], "{}"
                )

    def test_previous_response_replays_assistant_text_not_instructions(self):
        serving = make_serving()
        prev_response = Mock(id="resp_prev")
        prev_response.output = [
            ResponseReasoningItem(
                id="rs_prev", summary=[], type="reasoning", content=None, status=None
            ),
            ResponseOutputMessage(
                id="msg_prev",
                content=[
                    ResponseOutputText(
                        text="first answer part",
                        annotations=[],
                        type="output_text",
                        logprobs=None,
                    ),
                    ResponseOutputText(
                        text="second answer part",
                        annotations=[],
                        type="output_text",
                        logprobs=None,
                    ),
                ],
                role="assistant",
                status="completed",
                type="message",
            ),
        ]
        serving.msg_store["resp_prev"] = [
            {"role": "user", "content": "old input"},
            *[item.model_dump(exclude_none=True) for item in prev_response.output],
        ]

        request = ResponsesRequest(
            model="x",
            instructions="Be brief",
            previous_response_id="resp_prev",
            input="new input",
            store=False,
        )

        messages = serving._construct_input_messages(request, prev_response)

        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "Be brief"},
                {"role": "user", "content": "old input"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "first answer part"},
                        {"type": "text", "text": "second answer part"},
                    ],
                },
                {"role": "user", "content": "new input"},
            ],
        )

    def test_partial_on_an_input_message_does_not_reach_chat(self):
        """Moonshot ignores `partial` on the Responses API, and this path budgets
        and reports usage for a fresh assistant turn."""
        serving = make_serving()
        for content in ("1, 2,", [{"type": "output_text", "text": "1, 2,"}]):
            with self.subTest(content=content):
                request = ResponsesRequest(
                    model="x",
                    input=[
                        {"role": "user", "content": "Count to ten."},
                        {"role": "assistant", "content": content, "partial": True},
                    ],
                    store=False,
                )

                messages = serving._construct_input_messages(request)

                self.assertEqual(messages[-1]["role"], "assistant")
                self.assertNotIn("partial", messages[-1])

    def test_stored_tool_turn_matches_client_replay_without_old_instructions(self):
        publish(
            ServerArgs(model_path="dummy", enable_response_store=True), role="tokenizer"
        )
        for stream in (False, True):
            with self.subTest(stream=stream):
                serving = make_serving()
                serving.reasoning_parser = "deepseek-r1"
                serving.tool_call_parser = None
                request = ResponsesRequest(
                    model="x",
                    input="old input",
                    instructions="OLD INSTRUCTION",
                    tools=[{"type": "function", "name": "lookup"}],
                    tool_choice="required",
                    store=True,
                    stream=stream,
                )
                chunk = engine_chunk(
                    '<think>secret plan</think>[{"name":"lookup","parameters":{}}]',
                    finish=True,
                )
                if stream:
                    StreamFixture(serving, request).run([chunk])
                    response = serving.response_store[request.request_id]
                else:
                    context = SimpleContext()
                    context.append_output(chunk)

                    async def empty():
                        if False:
                            yield

                    response = asyncio.run(
                        serving.responses_full_generator(
                            request,
                            {},
                            empty(),
                            context,
                            "x",
                            Mock(),
                            RequestResponseMetadata(request_id=request.request_id),
                            require_reasoning=False,
                        )
                    )
                call = next(
                    item for item in response.output if item.type == "function_call"
                )
                result = {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": "answer 42",
                }
                for instructions in ("NEW INSTRUCTION", None):
                    followup = ResponsesRequest(
                        model="x",
                        previous_response_id=response.id,
                        input=[result],
                        instructions=instructions,
                        store=False,
                    )
                    explicit = ResponsesRequest(
                        model="x",
                        input=[{"role": "user", "content": "old input"}]
                        + [item.model_dump() for item in response.output]
                        + [result],
                        instructions=instructions,
                        store=False,
                    )
                    messages = serving._construct_input_messages(followup, response)
                    self.assertEqual(
                        messages, serving._construct_input_messages(explicit)
                    )
                    self.assertNotIn("OLD INSTRUCTION", str(messages))
                    self.assertIn("secret plan", str(messages))
                    self.assertIn(call.call_id, str(messages))
                self.assertEqual(
                    [item["type"] for item in serving.msg_store[response.id][1:]],
                    ["reasoning", "function_call"],
                )

    def test_harmony_instructions_are_rebuilt_for_each_request(self):
        serving = make_serving()
        serving.use_harmony = True
        previous = Mock(id="resp_previous", output=[])
        first = ResponsesRequest(
            model="x", input="old input", instructions="OLD INSTRUCTION"
        )
        messages = serving._construct_input_messages_with_harmony(first, None)
        serving.msg_store[previous.id] = messages[2:]
        for instructions in ("NEW INSTRUCTION", None):
            request = ResponsesRequest(
                model="x",
                input="next",
                instructions=instructions,
                previous_response_id=previous.id,
            )
            actual = serving._construct_input_messages_with_harmony(request, previous)
            expected = serving._construct_input_messages_with_harmony(request, None)
            self.assertEqual(actual[:2], expected[:2])
            self.assertEqual(actual[2:], messages[2:] + expected[2:])

    def test_harmony_replays_output_text_and_encoded_reasoning(self):
        from sglang.srt.entrypoints.harmony_utils import parse_response_input
        from sglang.srt.entrypoints.openai.responses_adapters import (
            encode_reasoning_state,
        )

        message = parse_response_input(
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "assistant-only secret 42"},
                ],
                "phase": "final_answer",
            },
            [],
        )
        self.assertEqual(message.content[0].text, "assistant-only secret 42")
        reasoning = parse_response_input(
            {
                "type": "reasoning",
                "encrypted_content": encode_reasoning_state("private plan"),
            },
            [],
        )
        self.assertEqual(reasoning.content[0].text, "private plan")
        self.assertEqual(reasoning.channel, "analysis")

    def test_harmony_replays_dict_tool_calls_and_results_in_one_input(self):
        serving = make_serving()
        request = ResponsesRequest(
            model="x",
            input=[
                {
                    "type": "function_call",
                    "name": "lookup",
                    "call_id": "call_1",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [{"type": "output_text", "text": "result"}],
                },
            ],
            store=False,
        )
        messages = serving._construct_input_messages_with_harmony(request, None)
        self.assertEqual(messages[-1].author.name, "functions.lookup")
        self.assertEqual(messages[-1].content[0].text, "result")

    def test_harmony_message_channels_map_to_phases(self):
        from sglang.srt.entrypoints.harmony_utils import (
            parse_output_message,
            parse_response_input,
        )

        for phase in ("commentary", "final_answer"):
            message = parse_response_input(
                {
                    "role": "assistant",
                    "content": "answer",
                    "phase": phase,
                },
                [],
            )
            (item,) = parse_output_message(message)
            self.assertEqual(item.phase, phase)
            self.assertEqual(item.content[0].text, "answer")

    def test_replay_preserves_reasoning_and_assistant_phases(self):
        serving = make_serving()
        request = ResponsesRequest(
            model="x",
            input=[
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "plan"}],
                },
                {"role": "assistant", "content": "working", "phase": "commentary"},
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "conclusion"}],
                },
                {"role": "assistant", "content": "answer", "phase": "final_answer"},
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "lookup"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_weather",
                    "name": "get_weather",
                    "arguments": "{}",
                },
            ],
            store=False,
        )
        messages = serving._construct_input_messages(request)
        self.assertEqual(
            [m.get("phase") for m in messages], ["commentary", "final_answer", None]
        )
        self.assertEqual(
            [m.get("content") for m in messages], ["working", "answer", None]
        )
        self.assertEqual(
            [m["reasoning_content"] for m in messages], ["plan", "conclusion", "lookup"]
        )
        self.assertEqual(messages[-1]["tool_calls"][0]["id"], "call_weather")

    def test_input_parts_normalized_for_chat_templates(self):
        serving = make_serving()
        request = ResponsesRequest(
            model="x",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "what is this?"},
                        {
                            "type": "input_image",
                            "image_url": "http://example.com/cat.png",
                        },
                    ],
                }
            ],
            store=False,
        )

        messages = serving._construct_input_messages(request)

        self.assertEqual(
            messages,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this?"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "http://example.com/cat.png",
                                "detail": "auto",
                            },
                        },
                    ],
                }
            ],
        )

    def test_previous_response_id_input_list_does_not_call_copy_module(self):
        serving = make_serving()
        serving.use_harmony = True
        prev = Mock(id="resp_prev")
        prev.output = [
            ResponseFunctionToolCall(
                arguments="{}",
                call_id="call_x",
                name="t",
                type="function_call",
                id="fc_x",
                status="completed",
            )
        ]
        request = ResponsesRequest(
            model="x",
            input=[{"role": "user", "content": "hi"}],
            previous_response_id="resp_prev",
            store=False,
        )
        try:
            serving._construct_input_messages_with_harmony(request, prev)
        except TypeError as exc:
            self.fail(f"copy() module-call regression: {exc}")
        except Exception:
            pass

    def test_replay_keeps_commentary_with_ordered_tool_calls(self):
        """Splitting commentary from its calls inserts an assistant sampling
        boundary before those calls, so replay must preserve one logical turn."""
        for call_count in (1, 2):
            with self.subTest(call_count=call_count):
                serving = make_serving()
                calls = [
                    {
                        "type": "function_call",
                        "call_id": f"call_{index}",
                        "name": f"tool_{index}",
                        "arguments": f'{{"index":{index}}}',
                    }
                    for index in range(call_count)
                ]
                outputs = [
                    {
                        "type": "function_call_output",
                        "call_id": f"call_{index}",
                        "output": f"result {index}",
                    }
                    for index in range(call_count)
                ]
                request = ResponsesRequest(
                    model="x",
                    input=[
                        {
                            "type": "reasoning",
                            "summary": [{"type": "summary_text", "text": "plan"}],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": "working",
                            "phase": "commentary",
                        },
                        *calls,
                        *outputs,
                        {
                            "type": "reasoning",
                            "summary": [{"type": "summary_text", "text": "conclusion"}],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": "answer",
                            "phase": "final_answer",
                        },
                    ],
                    store=False,
                )

                messages = serving._construct_input_messages(request)

                self.assertEqual(
                    messages,
                    [
                        {
                            "role": "assistant",
                            "reasoning_content": "plan",
                            "phase": "commentary",
                            "content": "working",
                            "tool_calls": [
                                {
                                    "id": f"call_{index}",
                                    "type": "function",
                                    "function": {
                                        "name": f"tool_{index}",
                                        "arguments": f'{{"index":{index}}}',
                                    },
                                }
                                for index in range(call_count)
                            ],
                        },
                        *[
                            {
                                "role": "tool",
                                "tool_call_id": f"call_{index}",
                                "content": f"result {index}",
                            }
                            for index in range(call_count)
                        ],
                        {
                            "role": "assistant",
                            "reasoning_content": "conclusion",
                            "phase": "final_answer",
                            "content": "answer",
                        },
                    ],
                )

        boundary_request = ResponsesRequest(
            model="x",
            input=[
                {
                    "type": "message",
                    "role": "assistant",
                    "content": "intermediate",
                    "phase": "commentary",
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": "done",
                    "phase": "final_answer",
                },
            ],
            store=False,
        )
        self.assertEqual(
            serving._construct_input_messages(boundary_request),
            [
                {
                    "role": "assistant",
                    "content": "intermediate",
                    "phase": "commentary",
                },
                {"role": "assistant", "content": "done", "phase": "final_answer"},
            ],
        )

    def test_replay_preserves_post_tool_text_and_ergo_order(self):
        ks = "open close reasoning_open reasoning_close function_open function_close"
        ids = (99, 100, 1, 2, 3, 4)
        proto = SimpleNamespace(**{f"{k}_id": v for k, v in zip(ks.split(), ids)})
        tok = SimpleNamespace(control_protocol=proto, encode=lambda s: [s] if s else [])
        fmt = lambda xs: "".join(f"<{x}>" if isinstance(x, int) else x for x in xs)
        em = serving_ergo.encode_messages
        enc = lambda ms, **kw: fmt(em(ms, tokenizer=tok, **kw))
        C, F = "commentary", "final_answer"
        ce, A = "\nCodeExecutor<99>", "\nAssistant<99>"
        st = lambda t: {"type": "summary_text", "text": t}
        r = lambda t: {"type": "reasoning", "summary": [st(t)]}
        mk = {"type": "message", "role": "assistant"}
        m = lambda t, p=None: {**mk, "content": t, **({"phase": p} if p else {})}
        ck = {"type": "function_call", "arguments": "{}"}
        c = lambda i, n="f": {**ck, "call_id": i, "name": n}
        o = lambda i, t: {"type": "function_call_output", "call_id": i, "output": t}
        base, srv = dict(model="x", store=False), make_serving()
        ds_it = [{"role": "user", "content": "hi"}, c("c1"), m("B"), o("c1", "ok")]
        srv.msg_store["p0"] = ds_it[:-1]
        ds_kw = ({"input": ds_it}, {"previous_response_id": "p0", "input": ds_it[-1:]})
        enc_ds, fn_m = encoding_dsv32.encode_messages, srv._construct_input_messages
        for kw in ds_kw:
            ms = [{"role": "system", "content": ""}]
            ms.extend(fn_m(ResponsesRequest(**base, **kw)))
            for tm in ("chat", "thinking"):
                self.assertIn("ok", enc_ds(ms, thinking_mode=tm))
        pairs = (("system", "s"), ("user", "u"), ("assistant", "a"), ("assistant", "b"))
        raw = [{"role": k, "content": v} for k, v in pairs]
        pay = {"model": "x", "messages": raw, "_joined_assistant_indices": [3]}
        cr = ChatCompletionRequest.model_validate(pay)
        ji0 = cr._joined_assistant_indices
        self.assertEqual(ji0, frozenset())
        self.assertNotIn("_joined_assistant_indices", cr.model_dump())
        cmsgs = [x.model_dump() for x in cr.messages]
        want = f"System<99>s<100>\nUser<99>u<100>{A}<1><2>a<100>{A}<1><2>b"
        for cont, tail in ((True, ""), (False, f"<100>{A}<1>")):
            out = enc(cmsgs, continue_final_message=cont, joined_indices=ji0)
            self.assertEqual(out, want + tail)
        fn_d = {"name": "f", "arguments": "{}"}
        tc = [{"id": "c1", "type": "function", "function": fn_d}]
        split = [raw[0], {"role": "assistant", "tool_calls": tc}, raw[2]]
        split.append({"role": "tool", "tool_call_id": "c1", "content": "r"})
        self.assertRaisesRegex(
            ValueError, "requires 1 results; got 0", em, split, tokenizer=tok
        )
        srv.chat_encoding_spec = "ergo"
        f0 = '{"name":"f","arguments":{}}'
        f1, f2 = f0.replace('"f"', '"f1"'), f0.replace('"f"', '"f2"')
        c1 = [r("R"), m("A", C), c("c1"), m("B", F), o("c1", "r")]
        c2 = [r("R"), c("c1"), m("B"), o("c1", "r")]
        c3 = [r("R1"), m("A", C), c("c1"), r("R2"), m("B", F), o("c1", "r")]
        c4 = [m("A", C), c("c1", "f1"), m("B", C), c("c2", "f2"), m("D", F)]
        c4 += [o("c2", "2"), o("c1", "1")]
        c5 = [m("a", C), m("b", F)]
        e1 = f"{A}<1>R<2>A<3>{f0}<4>B<100>{ce}r<100>"
        e2 = f"{A}<1>R<2><3>{f0}<4>B<100>{ce}r<100>"
        e3 = f"{A}<1>R1<2>A<3>{f0}<4><1>R2<2>B<100>{ce}r<100>"
        e4 = f"{A}<1><2>A<3>{f1}<4>B<3>{f2}<4>D<100>{ce}1<100>{ce}2<100>"
        e5 = f"{A}<1><2>a<100>{A}<1><2>b<100>"
        cases = ((c1, e1), (c2, e2), (c3, e3), (c4, e4), (c5, e5))
        for i, (it, exp) in enumerate(cases):
            srv.msg_store[f"r{i}"] = it[:-1]
            modes = ({"instructions": "s", "input": it}, {"input": it})
            modes += ({"previous_response_id": f"r{i}", "input": it[-1:]},)
            for kw in modes:
                ms = fn_m(ResponsesRequest(**base, **kw))
                ji = serving_ergo.ErgoChatEncodingAdapter.joined_assistant_indices(ms)
                got = fmt(em(ms, tokenizer=tok, joined_indices=ji)[4:-3])
                self.assertEqual(got, exp)
        vocab = {10: b'{"name":"f",', 11: b'"arguments":{"a":"hi', 12: b"ST", 13: b"OP"}
        vocab |= {14: b"\xc3", 15: b"\xa9", 16: b"hi ", 17: b"a", 18: b'"}}'}
        dec_n, eq = [0], self.assertEqual

        def _dec(xs):
            dec_n[0] += 1
            return b"".join(vocab.get(x, b"") for x in xs).decode("utf-8", "replace")

        dtok = SimpleNamespace(control_protocol=proto, eos_token_id=101, decode=_dec)
        kw_a = dict(tokenizer=dtok, reasoning_parser="ergo", tool_call_parser="ergo")
        adp = serving_ergo.ErgoChatEncodingAdapter(**kw_a, chat_hooks=None)
        kw_p = dict(request=None, require_reasoning=False, parse_tool_calls=True)
        fr_s, lps = {"type": "stop", "matched": "STOP"}, [f"lp{i}" for i in range(5)]
        ps_kw = {**kw_p, "output_ids": [3, 10, 11, 12, 13], "finish_reason": fr_s}
        segs = adp.parse_responses_segments(**ps_kw, output_logprobs=lps)
        raw_arg = '{"name":"f","arguments":{"a":"hi'
        eq(segs, (("content", raw_arg, ["lp1", "lp2"]),))
        kw_o = dict(starts_in_reasoning=False, parse_tool_calls=True)
        p_u8 = serving_ergo.ErgoOutputParser(dtok, **kw_o, stop=("é",))
        eq(p_u8.feed([3, 10, 11, 14]).segments, ())
        d_u8 = p_u8.finish([15], {"type": "stop", "matched": "é"})
        eq((d_u8.content, [pos for _, pos in p_u8._spans[-1]]), (raw_arg, [1, 2]))
        p_s = serving_ergo.ErgoOutputParser(dtok, **kw_o, stop=("aé",))
        out_s = "".join(p_s.feed([t]).content for t in (16, 17, 14))
        eq(out_s + p_s.finish([15], {"type": "stop", "matched": "aé"}).content, "hi ")
        dec_n[0], fr_l = 0, {"type": "length"}
        s0_kw = {**kw_p, "output_ids": [3, 10, 11, 11, 11], "finish_reason": fr_l}
        eq((adp.parse_responses_segments(**s0_kw)[0][0], dec_n[0]), ("content", 1))
        tc_kw = {**kw_p, "output_ids": [3, 10, 11, 18, 4], "finish_reason": fr_l}
        tc = adp.parse_responses_segments(**tc_kw)[0]
        eq((tc[0], tc[1].tool_index, tc[1].name), ("tool_call", 0, "f"))
        eq(tc[1].parameters, '{"a": "hi"}')
        kw_r = dict(starts_in_reasoning=True, parse_tool_calls=False)
        pr = serving_ergo.ErgoOutputParser(dtok, **kw_r, stream_reasoning=False)
        eq((pr.feed([16]).reasoning, pr.feed([2]).reasoning), ("", "hi "))
        eq((pr.feed([1, 17]).reasoning, pr.finish([], fr_l).reasoning), ("", "a"))
        from sglang.srt.entrypoints.ollama import protocol as op
        from sglang.srt.entrypoints.ollama import serving as osrv
        from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

        et, seen_ids = object.__new__(ErgoTokenizer), []
        et.control_protocol, et.encode = proto, lambda s: [ord(s[0])] if s else []

        async def _gen(req, _raw):
            seen_ids.append(req.input_ids)
            yield {"text": "ok", "meta_info": {}}

        om = SimpleNamespace(served_model_name="m", tokenizer=et, generate_request=_gen)
        ms = [{"role": "user", "content": "x"}]
        os = osrv.OllamaServing(om)
        for tk, tail in ((None, [99, 1]), (False, [99, 1, 2]), (True, [99, 1])):
            oreq = op.OllamaChatRequest(model="m", messages=ms, stream=False, think=tk)
            res = asyncio.run(os.handle_chat(oreq, None))
            eq((res.message.content, seen_ids[-1][-len(tail) :]), ("ok", tail))


class ChatToolForwardingTestCase(CustomTestCase):
    def test_make_request_passes_function_tools_to_chat_processing(self):
        serving = make_serving()
        seen = {}

        def fake_process(chat_request, is_multimodal, **_):
            seen["tools"] = chat_request.tools
            seen["tool_choice"] = chat_request.tool_choice
            seen["parallel_tool_calls"] = chat_request.parallel_tool_calls
            return MessageProcessingResult(
                prompt="prompt",
                prompt_ids=[1, 2, 3],
                image_data=None,
                audio_data=None,
                video_data=None,
                modalities=[],
                stop=["</s>"],
                tool_call_constraint=("json_schema", {"type": "object"}),
            )

        serving._process_messages = Mock(side_effect=fake_process)
        request = ResponsesRequest(
            model="x",
            input="call the tool",
            tools=[
                {
                    "type": "function",
                    "name": "lookup",
                    "parameters": {"type": "object"},
                }
            ],
            tool_choice="required",
            parallel_tool_calls=False,
            store=False,
        )

        messages, request_prompts, engine_prompts, processed = asyncio.run(
            serving._make_request(request, None, serving.tokenizer_manager.tokenizer)
        )

        self.assertEqual(messages, [{"role": "user", "content": "call the tool"}])
        self.assertEqual(request_prompts, [[1, 2, 3]])
        self.assertEqual(engine_prompts, [[1, 2, 3]])
        self.assertEqual(seen["tools"][0].function.name, "lookup")
        self.assertEqual(seen["tool_choice"], "required")
        self.assertFalse(seen["parallel_tool_calls"])
        self.assertEqual(processed.tool_call_constraint[0], "json_schema")

    def test_harmony_forced_choices_explain_missing_routing_constraints(self):
        serving = make_serving()
        serving.use_harmony = True
        for choice in ("none", "required", {"type": "function", "name": "lookup"}):
            request = ResponsesRequest(
                model="x",
                input="hi",
                tool_choice=choice,
                tools=[{"type": "function", "name": "lookup"}],
                store=False,
            )
            response = asyncio.run(serving.create_responses(request))
            self.assertEqual(response.status_code, 400)
            self.assertIn(b"recipient", response.body)
            self.assertIn(b"tool_choice", response.body)
        serving.tokenizer_manager.generate_request.assert_not_called()

    def test_required_tool_choice_without_function_tool_returns_400(self):
        serving = make_serving()
        request = ResponsesRequest(
            model="x",
            input="hi",
            tool_choice="required",
            tools=[{"type": "web_search"}, {"type": "mcp"}],
            store=False,
        )
        result = asyncio.run(serving.create_responses(request, raw_request=None))
        self.assertEqual(getattr(result, "status_code", None), 400)

    def test_kimi_k3_request_uses_chat_encoder_fields(self):
        serving = make_serving()
        self.enterContext(patch_passthrough_walle_if_uninstalled())
        serving.chat_encoding_spec = "kimi_k3"
        serving._encoding_adapter = serving._build_chat_encoding_adapter()
        serving.default_chat_template_kwargs = {}
        serving.template_manager.chat_template_name = None
        serving.tokenizer_manager.tokenizer.apply_chat_template.return_value = [4, 5, 6]
        request = ResponsesRequest(
            model="x",
            input="Explain <|kimi_image_placeholder|>",
            tools=[
                {
                    "type": "function",
                    "name": "lookup",
                    "parameters": {"type": "object"},
                }
            ],
            tool_choice="required",
            reasoning={"effort": "high"},
            store=False,
        )

        _, request_prompts, engine_prompts, _ = asyncio.run(
            serving._make_request(request, None, serving.tokenizer_manager.tokenizer)
        )

        call = serving.tokenizer_manager.tokenizer.apply_chat_template.call_args
        self.assertEqual(
            call.args[0][0]["content"], "Explain <| kimi_image_placeholder |>"
        )
        self.assertEqual(call.kwargs["thinking_effort"], "high")
        self.assertEqual(call.kwargs["tool_choice"], "required")
        self.assertEqual(call.kwargs["tools"][0]["function"]["name"], "lookup")
        self.assertEqual(request_prompts, [[4, 5, 6]])
        self.assertEqual(engine_prompts, [[4, 5, 6]])

    def test_k2_output_parser_reuses_effective_template_default(self):
        serving = make_serving()
        serving.reasoning_parser = "k2_horizon"
        serving.default_chat_template_kwargs = {"reasoning_effort": "low"}
        serving.template_manager.chat_template_name = None
        serving.tokenizer_manager.tokenizer.apply_chat_template.return_value = [4, 5, 6]
        request = ResponsesRequest(
            model="IFM/K2-Horizon-7B",
            input="hi",
            # Template kwargs are the final render inputs, so the server default
            # below takes precedence over this API convenience field.
            reasoning={"effort": "medium"},
            store=False,
        )

        asyncio.run(
            serving._make_request(request, None, serving.tokenizer_manager.tokenizer)
        )

        render_call = serving.tokenizer_manager.tokenizer.apply_chat_template.call_args
        self.assertEqual(render_call.kwargs["reasoning_effort"], "low")
        self.assertEqual(request.chat_template_kwargs["reasoning_effort"], "low")

        output_items = serving._make_response_output_items(
            request,
            "work</ifm|think_faster>\nanswer",
            tokenizer=Mock(),
            require_reasoning=True,
        )
        self.assertEqual(output_items[0].content[0].text, "work")
        self.assertEqual(output_items[1].content[0].text, "\nanswer")


class AllowedToolsResponsesTestCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        self.enterContext(patch_passthrough_walle_if_uninstalled())
        self.serving = make_serving()
        self.serving.chat_encoding_spec = "kimi_k3"
        self.serving.tool_call_parser = "kimi_k3"
        self.serving._encoding_adapter = self.serving._build_chat_encoding_adapter()
        self.serving.default_chat_template_kwargs = {}
        self.serving.template_manager.chat_template_name = None
        self.serving.tokenizer_manager.tokenizer.apply_chat_template.return_value = [
            1,
            2,
        ]
        self.internal_request = None

    @staticmethod
    def _request(mode="auto", names=("B",), **kwargs):
        return ResponsesRequest(
            model="x",
            input="Choose a tool.",
            store=False,
            tools=[
                {"type": "function", "name": name, "parameters": {"type": "object"}}
                for name in ("A", "B", "C")
            ],
            tool_choice={
                "type": "allowed_tools",
                "mode": mode,
                "tools": [{"type": "function", "name": name} for name in names],
            },
            **kwargs,
        )

    @staticmethod
    def _call(name="B", *, arguments="", count=1):
        return (
            "<|open|>tools<|sep|>"
            + "".join(
                f'<|open|>call tool="{name}" index="{index}"<|sep|>'
                f"{arguments}<|close|>call<|sep|>"
                for index in range(1, count + 1)
            )
            + "<|close|>tools<|sep|>"
        )

    def _complete(
        self, request, text="No tool needed.", *, chunk_size=1, finish_type="stop"
    ):
        self.internal_request = None

        async def generate(internal_request, raw_request):
            self.internal_request = internal_request
            ends = (
                [*range(chunk_size, len(text), chunk_size), len(text)]
                if request.stream
                else [len(text)]
            )
            for end in ends:
                chunk = engine_chunk(text[:end])
                chunk["meta_info"]["finish_reason"] = (
                    {"type": finish_type} if end == len(text) else None
                )
                yield chunk

        async def complete():
            self.serving.tokenizer_manager.generate_request = generate
            response = await self.serving.create_responses(request)
            if isinstance(response, StreamingResponse):
                return event_payloads(
                    await collect_stream_events(response.body_iterator)
                )
            return response

        return asyncio.run(complete())

    def test_subset_preserves_declarations_and_round_trips_wire_choice(self):
        """Restrict calls without trimming the prompt's tools or echoing auto."""
        for stream in (False, True):
            for mode in ("auto", "required"):
                with self.subTest(stream=stream, mode=mode):
                    request = self._request(mode=mode, stream=stream)
                    result = self._complete(request, self._call())
                    if stream:
                        self.assertEqual(result[-1]["type"], "response.completed")
                        response = result[-1]["response"]
                        self.assertTrue(
                            all(
                                event["response"]["tool_choice"] == request.tool_choice
                                for event in result
                                if "response" in event
                            )
                        )
                    else:
                        self.assertIsInstance(result, ResponsesResponse)
                        response = result.model_dump()
                    self.assertEqual(response["tool_choice"], request.tool_choice)
                    self.assertEqual(
                        [
                            item["name"]
                            for item in response["output"]
                            if item["type"] == "function_call"
                        ],
                        ["B"],
                    )
                    rendered = self.serving.tokenizer_manager.tokenizer.apply_chat_template.call_args
                    self.assertEqual(
                        [tool["function"]["name"] for tool in rendered.kwargs["tools"]],
                        ["A", "B", "C"],
                    )
                    grammar = Grammar.from_structural_tag(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                    self.assertTrue(_is_grammar_accept_string(grammar, self._call()))
                    self.assertFalse(
                        _is_grammar_accept_string(grammar, self._call("C"))
                    )
                    self.assertEqual(
                        _is_grammar_accept_string(grammar, "No tool needed."),
                        mode == "auto",
                    )

    def test_allowlist_preserves_reasoning_parallel_and_strict_options(self):
        self.serving.reasoning_parser = "kimi_k3"
        self.serving.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=True
        )
        arguments = (
            '<|open|>argument key="count" type="number"<|sep|>2<|close|>argument<|sep|>'
        )
        single = self._call(arguments=arguments)
        multiple = self._call(arguments=arguments, count=2)
        for stream in (False, True):
            for mode, thinking, parallel, strict in (
                ("auto", False, False, False),
                ("auto", True, True, True),
                ("required", False, True, False),
                ("required", True, False, True),
                ("auto", False, True, True),
                ("required", True, True, False),
            ):
                with (
                    self.subTest(
                        stream=stream,
                        mode=mode,
                        thinking=thinking,
                        parallel=parallel,
                        strict=strict,
                    ),
                    envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.OFF),
                ):
                    request = self._request(
                        mode=mode,
                        stream=stream,
                        parallel_tool_calls=parallel,
                        chat_template_kwargs={"thinking": thinking},
                    )
                    request.tools[1].strict = strict
                    request.tools[1].parameters = {
                        "type": "object",
                        "properties": {"count": {"type": "integer", "minimum": 1}},
                        "required": ["count"],
                        "additionalProperties": False,
                    }
                    forced_prefix = (
                        RESPONSE_CLOSE if mode == "required" and not thinking else ""
                    )
                    text = (
                        "Thinking." + THINK_CLOSE if thinking else forced_prefix
                    ) + (multiple if parallel else single)
                    result = self._complete(request, text)
                    if stream:
                        self.assertEqual(result[-1]["type"], "response.completed")
                        output = result[-1]["response"]["output"]
                    else:
                        self.assertIsInstance(result, ResponsesResponse)
                        output = result.model_dump()["output"]
                    calls = [item for item in output if item["type"] == "function_call"]
                    self.assertEqual(
                        [
                            (call["name"], meteorjson.loads(call["arguments"]))
                            for call in calls
                        ],
                        [("B", {"count": 2})] * (2 if parallel else 1),
                    )
                    reasoning = "".join(
                        part["text"]
                        for item in output
                        if item["type"] == "reasoning"
                        for part in item["content"]
                    )
                    self.assertEqual(reasoning, "Thinking." if thinking else "")
                    self.assertEqual(self.internal_request.require_reasoning, thinking)
                    grammar = Grammar.from_structural_tag(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                    self.assertTrue(
                        _is_grammar_accept_string(grammar, forced_prefix + single)
                    )
                    if forced_prefix:
                        self.assertFalse(_is_grammar_accept_string(grammar, single))
                    self.assertEqual(
                        _is_grammar_accept_string(grammar, forced_prefix + multiple),
                        parallel,
                    )
                    self.assertEqual(
                        _is_grammar_accept_string(
                            grammar, forced_prefix + self._call()
                        ),
                        not strict,
                    )

    def test_allowed_call_arguments_and_ids_agree_across_stream_events(self):
        text = (
            '<|open|>tools<|sep|><|open|>call tool="A" index="1"<|sep|>'
            '<|open|>argument key="city" type="string"<|sep|>'
            'Paris "rive"\\Seine\n雪<|close|>argument<|sep|>'
            '<|open|>argument key="days" type="number"<|sep|>2<|close|>argument<|sep|>'
            '<|open|>argument key="metadata" type="object"<|sep|>'
            '{"tags":["windy"],"enabled":true}<|close|>argument<|sep|>'
            '<|close|>call<|sep|><|open|>call tool="B" index="2"<|sep|>'
            '<|open|>argument key="ok" type="boolean"<|sep|>true<|close|>argument<|sep|>'
            "<|close|>call<|sep|><|close|>tools<|sep|>"
        )
        expected = [
            (
                "A",
                {
                    "city": 'Paris "rive"\\Seine\n雪',
                    "days": 2,
                    "metadata": {"tags": ["windy"], "enabled": True},
                },
            ),
            ("B", {"ok": True}),
        ]
        for mode in ("auto", "required"):
            with self.subTest(mode=mode, stream=False):
                full = self._complete(self._request(mode=mode, names=("A", "B")), text)
                self.assertIsInstance(full, ResponsesResponse)
                self.assertTrue(all(item.call_id for item in full.output))
                self.assertEqual(len({item.call_id for item in full.output}), 2)
                self.assertEqual(
                    [
                        (item.name, meteorjson.loads(item.arguments))
                        for item in full.output
                    ],
                    expected,
                )
            for chunk_size in (1, len(text)):
                with self.subTest(mode=mode, chunk_size=chunk_size):
                    events = self._complete(
                        self._request(mode=mode, names=("A", "B"), stream=True),
                        text,
                        chunk_size=chunk_size,
                    )
                    self.assertEqual(events[-1]["type"], "response.completed")
                    output = events[-1]["response"]["output"]
                    self.assertEqual(
                        [
                            (item["name"], meteorjson.loads(item["arguments"]))
                            for item in output
                        ],
                        expected,
                    )
                    self.assertEqual(
                        {item["type"] for item in output}, {"function_call"}
                    )
                    for key in ("id", "call_id"):
                        self.assertTrue(all(item[key] for item in output))
                        self.assertEqual(len({item[key] for item in output}), 2)
                    added = [
                        e for e in events if e["type"] == "response.output_item.added"
                    ]
                    done = [
                        e for e in events if e["type"] == "response.output_item.done"
                    ]
                    self.assertEqual([e["item"] for e in done], output)
                    self.assertEqual(len(added), len(output))
                    argument_events = [
                        e
                        for e in events
                        if e["type"]
                        in (
                            "response.function_call_arguments.delta",
                            "response.function_call_arguments.done",
                        )
                    ]
                    self.assertEqual(
                        {e["item_id"] for e in argument_events},
                        {item["id"] for item in output},
                    )
                    for index, item in enumerate(output):
                        for key in ("type", "id", "call_id", "name"):
                            self.assertEqual(added[index]["item"][key], item[key])
                        for event in (added[index], done[index]):
                            self.assertEqual(event["output_index"], index)
                        parts = [
                            e for e in argument_events if e["item_id"] == item["id"]
                        ]
                        self.assertEqual({e["output_index"] for e in parts}, {index})
                        self.assertEqual(
                            "".join(
                                e["delta"]
                                for e in parts
                                if e["type"].endswith(".delta")
                            ),
                            item["arguments"],
                        )
                        self.assertEqual(
                            [
                                e["arguments"]
                                for e in parts
                                if e["type"].endswith(".done")
                            ],
                            [item["arguments"]],
                        )
                    grammar = Grammar.from_structural_tag(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                    self.assertTrue(_is_grammar_accept_string(grammar, text))

    def test_allowlist_preserves_schema_admission_and_rendering(self):
        """Selecting a subset must not rewrite or reject previously accepted schemas."""
        # K3 validates every tool schema with Walle lite (which rejects invalid
        # types like "int" and "not_a_json_schema_type"), so test schema
        # preservation with Walle-valid schemas.
        for schema in (
            {"type": "object", "properties": {"n": {"type": "integer"}}},
            {"type": "object", "properties": {"label": {"type": "string"}}},
        ):
            for allowed in (False, True):
                with self.subTest(schema=schema, allowed=allowed):
                    request = self._request()
                    request.tools[2].parameters = deepcopy(schema)
                    if not allowed:
                        request.tool_choice = "auto"
                    result = self._complete(request)
                    self.assertIsInstance(result, ResponsesResponse)
                    self.assertEqual(request.tools[2].parameters, schema)
                    rendered = self.serving.tokenizer_manager.tokenizer.apply_chat_template.call_args
                    self.assertEqual(
                        rendered.kwargs["tools"][2]["function"]["parameters"], schema
                    )

    def test_allowed_tools_k3_template_hints_preserve_choice_and_grammar(self):
        """Responses must forward required/empty allowlist tool-use hints;
        its wire choice and grammar must retain the original allowlist.
        """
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
                        forced_prefix = (
                            RESPONSE_CLOSE if mode == "required" and names else ""
                        )
                        text = (
                            forced_prefix + self._call() if names else "No tool needed."
                        )
                        result = self._complete(request, text)
                        if stream:
                            self.assertEqual(result[-1]["type"], "response.completed")
                            response = result[-1]["response"]
                        else:
                            self.assertIsInstance(result, ResponsesResponse)
                            response = result.model_dump()
                        rendered = self.serving.tokenizer_manager.tokenizer.apply_chat_template.call_args
                        self.assertEqual(
                            rendered.kwargs.get("tool_choice"), expected_hint
                        )
                        self.assertEqual(
                            [
                                tool["function"]["name"]
                                for tool in rendered.kwargs["tools"]
                            ],
                            [tool["name"] for tool in original_fields["tools"]],
                        )
                        self.assertIs(request.tool_choice, original_choice)
                        self.assertEqual(
                            request.model_dump(include=fields), original_fields
                        )
                        self.assertEqual(response["tool_choice"], original_choice)
                        grammar = Grammar.from_structural_tag(
                            self.internal_request.sampling_params["structural_tag"]
                        )
                        self.assertTrue(_is_grammar_accept_string(grammar, text))
                        self.assertFalse(
                            _is_grammar_accept_string(
                                grammar, forced_prefix + self._call("C")
                            )
                        )

    def test_empty_allowlist_constrains_generation_with_or_without_tools(self):
        for stream in (False, True):
            for mode, declared in (
                ("auto", False),
                ("auto", True),
                ("required", False),
                ("required", True),
            ):
                with self.subTest(mode=mode, stream=stream, declared=declared):
                    request = self._request(mode=mode, names=(), stream=stream)
                    if not declared:
                        request.tools = []
                    result = self._complete(request)
                    if stream:
                        self.assertEqual(result[-1]["type"], "response.completed")
                        output = result[-1]["response"]["output"]
                    else:
                        self.assertIsInstance(result, ResponsesResponse)
                        output = result.model_dump()["output"]
                    self.assertEqual([item["type"] for item in output], ["message"])
                    grammar = Grammar.from_structural_tag(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                    self.assertTrue(
                        _is_grammar_accept_string(grammar, "No tool needed.")
                    )
                    self.assertFalse(_is_grammar_accept_string(grammar, self._call()))

    def test_invalid_function_references_fail_before_generation(self):
        for stream in (False, True):
            for mode in ("auto", "required"):
                with self.subTest(stream=stream, mode=mode):
                    response = self._complete(
                        self._request(mode, names=("missing",), stream=stream)
                    )
                    self.assertEqual(response.status_code, 400)
                    self.assertIsNone(self.internal_request)
            with self.subTest(stream=stream, custom_only=True):
                request = self._request(stream=stream)
                request.tools[1].type = "custom"
                response = self._complete(request, self._call())
                self.assertEqual(response.status_code, 400)
                self.assertIsNone(self.internal_request)

    def test_tool_result_continuation_uses_new_allowlist_without_rewriting_history(
        self,
    ):
        self.serving.enable_response_store = True
        for stream in (False, True):
            with self.subTest(stream=stream):
                first = self._request(names=("A",), stream=stream)
                first.store = True
                result = self._complete(first, self._call("A"))
                if stream:
                    self.assertEqual(result[-1]["type"], "response.completed")
                    previous = result[-1]["response"]
                else:
                    self.assertIsInstance(result, ResponsesResponse)
                    previous = result.model_dump()
                previous_id = previous["id"]
                call_id = previous["output"][0]["call_id"]
                history = deepcopy(self.serving.msg_store[previous_id])
                stored_response = self.serving.response_store[previous_id].model_dump()
                self.assertEqual(stored_response["tool_choice"], first.tool_choice)

                request = self._request(previous_response_id=previous_id, stream=stream)
                request.input = [
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": "answer 42",
                    }
                ]
                result = self._complete(request, self._call())
                if stream:
                    self.assertEqual(result[-1]["type"], "response.completed")
                    response = result[-1]["response"]
                else:
                    self.assertIsInstance(result, ResponsesResponse)
                    response = result.model_dump()
                self.assertEqual(response["output"][0]["name"], "B")
                self.assertEqual(response["tool_choice"], request.tool_choice)
                self.assertEqual(
                    self.serving.response_store[previous_id].model_dump(),
                    stored_response,
                )
                self.assertEqual(self.serving.msg_store[previous_id], history)

                rendered = self.serving.tokenizer_manager.tokenizer.apply_chat_template.call_args
                messages = rendered.args[0]
                self.assertEqual(
                    [m["role"] for m in messages], ["user", "assistant", "tool"]
                )
                self.assertEqual(messages[0]["content"], "Choose a tool.")
                historical_call = messages[1]["tool_calls"][0]
                self.assertEqual(historical_call["id"], call_id)
                self.assertEqual(historical_call["function"]["name"], "A")
                self.assertEqual(messages[2]["tool_call_id"], call_id)
                self.assertEqual(messages[2]["content"], "answer 42")
                self.assertEqual(
                    [tool["function"]["name"] for tool in rendered.kwargs["tools"]],
                    ["A", "B", "C"],
                )
                grammar = Grammar.from_structural_tag(
                    self.internal_request.sampling_params["structural_tag"]
                )
                self.assertFalse(_is_grammar_accept_string(grammar, self._call("A")))
                self.assertTrue(_is_grammar_accept_string(grammar, self._call()))

    def test_k3_parser_installs_grammar_without_native_encoder(self):
        """A generic chat template must not disable the selected K3 tool grammar."""
        self.serving.chat_encoding_spec = None
        self.serving._encoding_adapter = self.serving._build_chat_encoding_adapter()
        for mode in ("auto", "required"):
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    result = self._complete(
                        self._request(mode=mode, stream=stream), self._call()
                    )
                    if stream:
                        self.assertEqual(result[-1]["type"], "response.completed")
                    else:
                        self.assertIsInstance(result, ResponsesResponse)
                    grammar = Grammar.from_structural_tag(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                    self.assertTrue(_is_grammar_accept_string(grammar, self._call()))
                    self.assertFalse(
                        _is_grammar_accept_string(grammar, self._call("C"))
                    )
                    self.assertEqual(
                        _is_grammar_accept_string(grammar, "No tool needed."),
                        mode == "auto",
                    )

    def test_unsupported_parser_does_not_fall_back_to_auto(self):
        for encoder, parser, harmony in (
            (None, None, False),
            ("kimi_k3", "hermes", False),
            (None, None, True),
        ):
            with self.subTest(encoder=encoder, parser=parser, harmony=harmony):
                self.serving.chat_encoding_spec = encoder
                self.serving.tool_call_parser = parser
                self.serving._encoding_adapter = (
                    self.serving._build_chat_encoding_adapter()
                )
                self.serving.use_harmony = harmony
                response = self._complete(self._request())
                self.assertEqual(response.status_code, 400)
                self.assertIn(b"allowed_tools", response.body)
                self.assertIsNone(self.internal_request)

    def test_text_format_conflicts_but_plain_text_does_not(self):
        for stream in (False, True):
            for mode in ("auto", "required"):
                for fmt in (
                    {"type": "json_object"},
                    *[
                        {
                            "type": "json_schema",
                            "name": "answer",
                            "schema": {"type": "object"},
                            "strict": strict,
                        }
                        for strict in (None, False, True)
                    ],
                ):
                    with self.subTest(stream=stream, mode=mode, fmt=fmt):
                        response = self._complete(
                            self._request(
                                mode=mode, stream=stream, text={"format": fmt}
                            )
                        )
                        self.assertEqual(response.status_code, 400)
                        self.assertIn(b"text.format", response.body)
                        self.assertIsNone(self.internal_request)
        result = self._complete(
            self._request(text={"format": {"type": "text"}}), self._call()
        )
        self.assertIsInstance(result, ResponsesResponse)

    # With Walle on, a non-object root is a 400 before any grammar is built.
    @envs.SGLANG_ENABLE_KIMI_K3_WALLE.override(False)
    def test_constraint_failure_uses_existing_fallback(self):
        for mode in ("auto", "required"):
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    request = self._request(mode=mode, stream=stream)
                    request.tools[1].strict = True
                    request.tools[1].parameters = {"type": "array"}
                    response = self._complete(request)
                    if stream:
                        self.assertEqual(response[-1]["type"], "response.completed")
                    else:
                        self.assertIsInstance(response, ResponsesResponse)
                        self.assertEqual(response.status, "completed")
                    self.assertIsNotNone(self.internal_request)
                    self.assertIsNone(
                        self.internal_request.sampling_params.get("structural_tag")
                    )
                    self.assertIsNone(
                        self.internal_request.sampling_params.get("json_schema")
                    )

    def test_allowed_tools_preserves_existing_output_parsing(self):
        """Grammar selection must not add rejection to the native parser's output."""
        text = (
            '<|open|>tools<|sep|><|open|>call tool="A" index="1"<|sep|>'
            '<|open|>argument key="body" type="string"<|sep|><|close|>call<|sep|>'
            '<|open|>call tool="C" index="2"<|sep|><|close|>call<|sep|>'
            "<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>"
        )
        for mode in ("auto", "required"):
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    outputs = []
                    for allowed in (False, True):
                        request = self._request(
                            mode=mode, names=("A", "B"), stream=stream
                        )
                        if not allowed:
                            request.tool_choice = mode
                        result = self._complete(request, text)
                        if stream:
                            self.assertEqual(result[-1]["type"], "response.completed")
                            output = result[-1]["response"]["output"]
                        else:
                            self.assertIsInstance(result, ResponsesResponse)
                            output = result.model_dump()["output"]
                        outputs.append(
                            [
                                {
                                    k: v
                                    for k, v in item.items()
                                    if k not in ("id", "call_id")
                                }
                                for item in output
                            ]
                        )
                    self.assertEqual(outputs[0], outputs[1])
                    grammar = Grammar.from_structural_tag(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                    self.assertTrue(_is_grammar_accept_string(grammar, text))

    def test_required_preserves_incomplete_output_on_both_pd_workers(self):
        """Incomplete PD output must retain its finish reason on both workers."""
        for mode in ("prefill", "decode"):
            publish(
                ServerArgs(model_path="dummy", disaggregation_mode=mode),
                role="tokenizer",
            )
            self.serving = OpenAIServingResponses(
                self.serving.tokenizer_manager, self.serving.template_manager
            )
            self.serving.chat_encoding_spec = "kimi_k3"
            self.serving.tool_call_parser = "kimi_k3"
            self.serving._encoding_adapter = self.serving._build_chat_encoding_adapter()
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    result = self._complete(
                        self._request(
                            mode="required",
                            stream=stream,
                            max_output_tokens=512,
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
                        self.assertEqual(result[-1]["type"], "response.incomplete")
                        self.assertEqual(result[-1]["response"]["status"], "incomplete")
                        self.assertIsNone(result[-1]["response"]["error"])
                    else:
                        self.assertIsInstance(result, ResponsesResponse)
                        self.assertEqual(result.status, "incomplete")
                        self.assertIsNone(result.error)

    def test_required_preserves_length_truncation_before_a_call(self):
        """A truncated grammar-valid prefix must not become a validation error."""
        header = '<|open|>tools<|sep|><|open|>call tool="B" index="1"<|sep|>'
        # A complete header has already opened a streamed item. A cut before
        # its separator cannot expose a call, and whole responses need a closer.
        for stream, prefix, expected_calls in (
            (False, header, []),
            (True, header.removesuffix("<|sep|>"), []),
            (True, header, [("B", "incomplete")]),
        ):
            with self.subTest(stream=stream, prefix=prefix):
                result = self._complete(
                    self._request(mode="required", stream=stream),
                    prefix,
                    finish_type="length",
                )
                compiler = GrammarCompiler(
                    TokenizerInfo([bytes([i]) for i in range(256)])
                )
                matcher = GrammarMatcher(
                    compiler.compile_structural_tag(
                        self.internal_request.sampling_params["structural_tag"]
                    )
                )
                self.assertTrue(matcher.accept_string(prefix))
                self.assertFalse(matcher.is_completed())
                if stream:
                    self.assertEqual(result[-1]["type"], "response.incomplete")
                    response = result[-1]["response"]
                else:
                    self.assertIsInstance(result, ResponsesResponse)
                    response = result.model_dump()
                self.assertEqual(response["status"], "incomplete")
                self.assertIsNone(response["error"])
                self.assertEqual(
                    [
                        (item["name"], item["status"])
                        for item in response["output"]
                        if item["type"] == "function_call"
                    ],
                    expected_calls,
                )


class KimiK3AdditionalToolsTestCase(CustomTestCase):
    """An ``additional_tools`` input item declares K3 tools mid-conversation."""

    TOOL = {
        "type": "function",
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }
    # The same tool in the shape K3 renders from a system message without content.
    CHAT_TOOL = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": TOOL["parameters"]},
    }

    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        self.enterContext(patch_passthrough_walle_if_uninstalled())
        publish(
            ServerArgs(model_path="dummy", enable_response_store=True),
            role="tokenizer",
        )
        self.serving = make_serving()
        self.serving.chat_encoding_spec = "kimi_k3"
        self.serving.tool_call_parser = "kimi_k3"
        self.serving._encoding_adapter = self.serving._build_chat_encoding_adapter()
        self.serving.supports_inline_system = (
            self.serving._resolve_inline_system_support()
        )
        self.serving.default_chat_template_kwargs = {}
        self.serving.template_manager.chat_template_name = None
        self.render = self.serving.tokenizer_manager.tokenizer.apply_chat_template
        self.render.return_value = [1, 2]

    @staticmethod
    def _declare(*tools):
        return {"type": "additional_tools", "role": "developer", "tools": list(tools)}

    @staticmethod
    def _call(value, *, tool="get_weather", key="city"):
        return (
            f'<|open|>tools<|sep|><|open|>call tool="{tool}" index="1"<|sep|>'
            f'<|open|>argument key="{key}" type="string"<|sep|>{value}'
            "<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>"
        )

    def _respond(self, request, text, *, stream_events=None):
        async def generate(internal_request, raw_request):
            for end in ([len(text) // 2] if request.stream else []) + [len(text)]:
                chunk = engine_chunk(text[:end])
                chunk["meta_info"]["finish_reason"] = (
                    {"type": "stop"} if end == len(text) else None
                )
                yield chunk

        async def respond():
            self.serving.tokenizer_manager.generate_request = generate
            response = await self.serving.create_responses(request)
            if isinstance(response, StreamingResponse):
                events = event_payloads(
                    await collect_stream_events(response.body_iterator)
                )
                self.assertEqual(events[-1]["type"], "response.completed")
                if stream_events is not None:
                    stream_events.extend(events)
                return ResponsesResponse.model_validate(events[-1]["response"])
            return response

        return asyncio.run(respond())

    def test_stops_reasoning_written_without_thinking(self):
        """Responses stops on the think close only when reasoning is off and the
        answer is not JSON."""
        for effort, text, stops in (
            ("none", None, True),
            ("high", None, False),
            ("none", {"format": {"type": "json_object"}}, False),
        ):
            with self.subTest(effort=effort, text=text):
                captured = {}

                async def generate(internal_request, raw_request):
                    captured["stop"] = internal_request.sampling_params.get("stop")
                    chunk = engine_chunk("ok")
                    chunk["meta_info"]["finish_reason"] = {"type": "stop"}
                    yield chunk

                self.serving.tokenizer_manager.generate_request = generate
                asyncio.run(
                    self.serving.create_responses(
                        ResponsesRequest(
                            model="x",
                            input="Hi",
                            reasoning={"effort": effort},
                            text=text,
                            stop=["END"],
                        )
                    )
                )
                self.assertIn("END", captured["stop"])
                self.assertEqual(THINK_CLOSE in captured["stop"], stops)

    def test_client_stops_end_at_the_tools_channel(self):
        """With a tool-call parser, the client's stops end at the tools open's
        special tokens, so a stop in call arguments keeps the call; the server's
        tools close stop still applies to the whole output, even when the client
        sends the same stop."""
        tools_open = [900, 911, 902]
        tokenizer = self.serving.tokenizer_manager.tokenizer
        tokenizer.encode.side_effect = lambda text, add_special_tokens=False: (
            tools_open if text == TOOLS_OPEN else []
        )
        tokenizer.convert_tokens_to_ids.side_effect = {
            "<|open|>": 900,
            "<|sep|>": 902,
        }.get
        for tools, expected in (
            ([self.TOOL], (tools_open, [TOOLS_CLOSE])),
            ([], None),
        ):
            with self.subTest(tools=tools):
                captured = {}

                async def generate(internal_request, raw_request):
                    captured["params"] = internal_request.sampling_params
                    chunk = engine_chunk("ok")
                    chunk["meta_info"]["finish_reason"] = {"type": "stop"}
                    yield chunk

                self.serving.tokenizer_manager.generate_request = generate
                asyncio.run(
                    self.serving.create_responses(
                        ResponsesRequest(
                            model="x",
                            input="Hi",
                            tools=tools,
                            stop=["Shanghai", TOOLS_CLOSE],
                        )
                    )
                )
                self.assertEqual(
                    get_request_tool_calls_start(
                        captured["params"].get("custom_params")
                    ),
                    expected,
                )

    def test_declares_tools_in_place_and_parses_their_calls(self):
        """Declared tools render at their position and their calls are parsed."""
        before = {"role": "user", "content": "Hi"}
        after = {"role": "user", "content": "Weather in Paris?"}
        for stream in (False, True):
            for tools in ([], [{"type": "function", "name": "lookup"}]):
                with self.subTest(stream=stream, tools=tools):
                    response = self._respond(
                        ResponsesRequest(
                            model="x",
                            input=[before, self._declare(self.TOOL), after],
                            tools=tools,
                            stream=stream,
                            store=False,
                        ),
                        self._call("Paris"),
                    )

                    (call,) = response.output
                    self.assertEqual(
                        (call.type, call.name, meteorjson.loads(call.arguments)),
                        ("function_call", "get_weather", {"city": "Paris"}),
                    )
                    rendered = self.render.call_args
                    messages = [
                        {k: v for k, v in message.items() if v is not None}
                        for message in rendered.args[0]
                    ]
                    declaration = {
                        "role": "system",
                        "content": "",
                        "tools": [self.CHAT_TOOL],
                    }
                    self.assertEqual(messages, [before, declaration, after])
                    # Request-level tools keep their own section.
                    self.assertEqual(
                        [t["function"]["name"] for t in rendered.kwargs["tools"] or []],
                        [t["name"] for t in tools],
                    )

    @staticmethod
    def _lookup_history(*ids):
        history = [{"role": "user", "content": "Hi"}]
        for call_id in ids:
            history.append(
                {
                    "type": "function_call",
                    "name": "lookup",
                    "arguments": "{}",
                    "call_id": call_id,
                }
            )
            history.append(
                {"type": "function_call_output", "call_id": call_id, "output": "ok"}
            )
        return history

    def test_k3_function_call_ids_across_replay_and_stored_responses(self):
        history = self._lookup_history("lookup_2", "lookup_1", "call_abc")
        for stream in (False, True):
            with self.subTest(stream=stream):
                events = []
                first = self._respond(
                    ResponsesRequest(
                        model="x", input=history, tools=[self.TOOL], stream=stream
                    ),
                    self._call("Paris"),
                    stream_events=events,
                )
                (call,) = first.output
                self.assertEqual(call.call_id, "get_weather_3")
                self.assertTrue(call.id.startswith("fc_"))
                messages = self.render.call_args.args[0]
                self.assertEqual(messages[-1]["tool_call_id"], "call_abc")
                if stream:
                    for kind in ("added", "done"):
                        (item,) = [
                            e["item"]
                            for e in events
                            if e["type"] == f"response.output_item.{kind}"
                            and e["item"]["type"] == "function_call"
                        ]
                        self.assertEqual(
                            (item["id"], item["call_id"]), (call.id, call.call_id)
                        )
                result = {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": "Sunny",
                }
                followup = self._respond(
                    ResponsesRequest(
                        model="x",
                        previous_response_id=first.id,
                        input=[result],
                        tools=[self.TOOL],
                        stream=stream,
                    ),
                    self._call("Lyon"),
                )
                self.assertEqual(followup.output[0].call_id, "get_weather_4")

    def test_k3_parallel_ids_ignore_lower_occupied_ids_for_other_calls(self):
        """The first call to a different function leaves search_4 available."""
        history = self._lookup_history("lookup_2", "search_3")
        text = (
            TOOLS_OPEN
            + '<|open|>call tool="time" index="1"<|sep|><|close|>call<|sep|>'
            + '<|open|>call tool="search" index="2"<|sep|><|close|>call<|sep|>'
            + TOOLS_CLOSE
        )
        for stream in (False, True):
            with self.subTest(stream=stream):
                response = self._respond(
                    ResponsesRequest(
                        model="x",
                        input=history,
                        tools=[
                            dict(self.TOOL, name=name) for name in ("time", "search")
                        ],
                        stream=stream,
                    ),
                    text,
                )
                self.assertEqual(
                    [call.call_id for call in response.output], ["time_3", "search_4"]
                )

    def test_k3_stored_replay_reserves_legacy_and_renamed_ids(self):
        self.serving.msg_store["resp_prev"] = [
            {
                "type": "function_call",
                "name": "lookup",
                "id": "lookup_7",
                "arguments": "{}",
            },
            {
                "role": "Assistant",
                "tool_calls": [
                    {"id": "get_weather_8", "function": {"name": "lookup"}},
                    {"id": "get_weather_10", "function": {"name": "lookup"}},
                ],
            },
        ]
        req = ResponsesRequest(model="x", previous_response_id="resp_prev", input="Hi")
        calls = [
            ToolCallItem(name="get_weather", tool_index=i, parameters="{}")
            for i in range(2)
        ]
        items = self.serving._output_items(req, None, None, calls, set(), None)
        self.assertEqual(
            [i.call_id for i in items], ["get_weather_9", "get_weather_11"]
        )

    def test_previous_response_keeps_declared_tools_callable(self):
        """Tools declared in a stored response stay callable in a follow-up."""
        first = self._respond(
            ResponsesRequest(
                model="x",
                input=[self._declare(self.TOOL), {"role": "user", "content": "Hi"}],
            ),
            self._call("Paris"),
        )
        result = {
            "type": "function_call_output",
            "call_id": first.output[0].call_id,
            "output": "Sunny",
        }

        followup = self._respond(
            ResponsesRequest(model="x", previous_response_id=first.id, input=[result]),
            self._call("Lyon"),
        )

        (call,) = followup.output
        self.assertEqual(first.output[0].call_id, "get_weather_0")
        self.assertEqual(call.call_id, "get_weather_1")
        self.assertEqual(
            (call.name, meteorjson.loads(call.arguments)),
            ("get_weather", {"city": "Lyon"}),
        )
        messages = self.render.call_args.args[0]
        self.assertEqual(
            [message["role"] for message in messages],
            ["system", "user", "assistant", "tool"],
        )
        self.assertEqual(messages[0]["tools"], [self.CHAT_TOOL])

    def test_declared_custom_tool_returns_custom_tool_calls(self):
        """Custom tools declared mid-conversation return custom_tool_call items."""
        apply_patch = {
            "type": "custom",
            "name": "apply_patch",
            "format": {
                "type": "grammar",
                "syntax": "lark",
                "definition": "start: /.+/",
            },
        }
        fix = {"role": "user", "content": "Fix it."}
        for stream in (False, True):
            with self.subTest(stream=stream):
                response = self._respond(
                    ResponsesRequest(
                        model="x",
                        input=[self._declare(apply_patch), fix],
                        stream=stream,
                        store=False,
                    ),
                    self._call("*** Begin Patch", tool="apply_patch", key="input"),
                )

                (call,) = response.output
                self.assertEqual(
                    (call.type, call.name, call.input),
                    ("custom_tool_call", "apply_patch", "*** Begin Patch"),
                )

    def test_accepts_only_declarations_k3_can_render(self):
        """Unsupported declarations fail instead of being silently dropped."""
        namespace = {"type": "namespace", "name": "ns", "tools": [self.TOOL]}
        cases = {
            # Kimi's Responses schema sets no minimum on additional_tools.tools.
            "no tools": ("kimi_k3", [], True),
            "namespace": ("kimi_k3", [namespace], False),
            "name with a dot": ("kimi_k3", [{**self.TOOL, "name": "ns.f"}], False),
            "other encoding": (None, [self.TOOL], False),
        }
        for case, (spec, tools, accepted) in cases.items():
            with self.subTest(case):
                self.serving.chat_encoding_spec = spec
                self.serving._encoding_adapter = (
                    self.serving._build_chat_encoding_adapter()
                )
                request = ResponsesRequest(
                    model="x", input=[self._declare(*tools)], store=False
                )
                response = self._respond(request, "ok")
                if accepted:
                    self.assertIsInstance(response, ResponsesResponse)
                else:
                    self.assertEqual(response.status_code, 400)


class ReasoningRequestForwardingTestCase(CustomTestCase):
    def test_create_responses_uses_processed_reasoning_state(self):
        serving = make_serving()
        serving.reasoning_parser = "deepseek-r1"
        serving.default_chat_template_kwargs = {"thinking": False}
        serving.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=True
        )
        rendered = MessageProcessingResult(
            prompt="prompt",
            prompt_ids=[1, 2, 3],
            image_data=None,
            audio_data=None,
            video_data=None,
            modalities=[],
            stop=[],
            reasoning_end_token_ids=[41, 42],
        )
        captured = {}

        async def fake_generate(
            request_id,
            request_prompt,
            adapted_request,
            sampling_params,
            context,
            **kwargs,
        ):
            captured["adapted_request"] = adapted_request
            context.append_output(
                {
                    "text": "done",
                    "meta_info": {
                        "prompt_tokens": 3,
                        "completion_tokens": 1,
                        "cached_tokens": 0,
                    },
                }
            )
            yield context

        serving._generate_with_builtin_tools = fake_generate
        request = ResponsesRequest(
            model="x",
            input="answer",
            request_id="resp_reasoning",
            store=False,
        )

        with (
            patch.object(
                serving, "_apply_conversation_template", return_value=rendered
            ),
            patch(
                "sglang.srt.entrypoints.openai.serving_responses.ReasoningParser"
            ) as parser_cls,
        ):
            parser_cls.return_value.parse_non_stream.return_value = (None, "done")
            response = asyncio.run(serving.create_responses(request))

        self.assertEqual(response.status, "completed")
        self.assertFalse(captured["adapted_request"].require_reasoning)
        self.assertEqual(
            captured["adapted_request"].sampling_params["custom_params"][
                REQUEST_REASONING_END_TOKEN_IDS_KEY
            ],
            [41, 42],
        )
        self.assertFalse(parser_cls.call_args.kwargs["force_reasoning"])


class SkipSpecialTokensForwardingTestCase(CustomTestCase):
    """The skip_special_tokens override from _process_messages must reach the
    engine sampling params; muse's channel markers die in detok otherwise."""

    def _create_responses_sampling_params(self, serving):
        serving.default_chat_template_kwargs = None
        rendered = MessageProcessingResult(
            prompt="prompt",
            prompt_ids=[1, 2, 3],
            image_data=None,
            audio_data=None,
            video_data=None,
            modalities=[],
            stop=[],
        )
        captured = {}

        async def fake_generate(
            request_id,
            request_prompt,
            adapted_request,
            sampling_params,
            context,
            **kwargs,
        ):
            captured["sampling_params"] = sampling_params
            context.append_output(
                {
                    "text": "done",
                    "meta_info": {
                        "prompt_tokens": 3,
                        "completion_tokens": 1,
                        "cached_tokens": 0,
                    },
                }
            )
            yield context

        serving._generate_with_builtin_tools = fake_generate
        request = ResponsesRequest(
            model="x",
            input="answer",
            request_id="resp_skip_special",
            store=False,
        )

        with (
            patch.object(
                serving, "_apply_conversation_template", return_value=rendered
            ),
            patch(
                "sglang.srt.entrypoints.openai.serving_responses.ReasoningParser"
            ) as parser_cls,
        ):
            parser_cls.return_value.parse_non_stream.return_value = (None, "done")
            response = asyncio.run(serving.create_responses(request))

        self.assertEqual(response.status, "completed")
        return captured["sampling_params"]

    def test_marker_preserving_parser_disables_skip_special_tokens(self):
        serving = make_serving()
        serving.reasoning_parser = "muse"
        params = self._create_responses_sampling_params(serving)
        self.assertFalse(params["skip_special_tokens"])

    def test_default_parser_keeps_skip_special_tokens(self):
        serving = make_serving()
        params = self._create_responses_sampling_params(serving)
        # The chat request's True is a synthesized default (ResponsesRequest has
        # no such field), so leave it unset for --preferred-sampling-params.
        self.assertNotIn("skip_special_tokens", params)

    def test_response_template_parser_keeps_special_tokens_unspaced(self):
        serving = make_serving()
        serving.reasoning_parser = "response_template"
        serving._reasoning_detector = ResponseTemplateReasoningDetector(
            response_template={
                "start_anchor": "<assistant>",
                "fields": {"content": {"content": "text"}},
            },
        )
        params = self._create_responses_sampling_params(serving)
        self.assertFalse(params["skip_special_tokens"])
        self.assertFalse(params["spaces_between_special_tokens"])


class ResponseTemplateRequiredToolTestCase(CustomTestCase):
    # Every field is delimited, so the template gives no field to the JSON.
    TEMPLATE = {
        "start_anchor": "<assistant>",
        "fields": {
            "thinking": {"open": "<think>", "close": "</think>"},
            "content": {"open": "<answer>", "close": "</answer>"},
            "tool_calls": {
                "open_pattern": r"<call:(?P<name>\w+)>",
                "close": "</call>",
                "content": "json",
                "repeats": True,
                "transform": {
                    "type": "function",
                    "function": {"name": "{name}", "arguments": "{content}"},
                },
            },
        },
    }

    # A call after the reasoning, closed by the tool closer detokenization keeps.
    _CALL = (
        '<think>Check the forecast.</think><call:get_weather>{"city": "Paris"}</call>'
    )
    _BEAM = {"reasoning_parser": "beam", "tool_call_parser": "beam"}

    @staticmethod
    def _output(text, matched):
        return {
            "text": text,
            "meta_info": {
                "prompt_tokens": 3,
                "completion_tokens": 9,
                "cached_tokens": 0,
                "finish_reason": {"type": "stop", "matched": matched},
            },
        }

    def _respond(
        self,
        stream,
        *,
        output,
        reasoning_parser="response_template",
        tool_call_parser="response_template",
        **request_fields,
    ):
        serving = make_serving()
        serving.default_chat_template_kwargs = None
        serving.reasoning_parser = reasoning_parser
        serving.tool_call_parser = tool_call_parser
        serving._reasoning_detector = (
            ReasoningParser.DetectorMap[reasoning_parser](
                response_template=self.TEMPLATE
            )
            if reasoning_parser
            else None
        )
        # Always-on reasoning: the output grammar starts after the reasoning.
        serving.template_manager.reasoning_config = (
            ReasoningToggleConfig(special_case="always") if reasoning_parser else None
        )
        tokenizer = serving.tokenizer_manager.tokenizer
        tokenizer.response_template = self.TEMPLATE
        tokenizer.encode.side_effect = lambda literal, **_: (
            [7] if literal == "</call>" else [1, 2, 3]
        )
        tokenizer.decode.return_value = "<assistant>"

        async def fake_generate(
            request_id, request_prompt, adapted_request, sampling_params, context, **_
        ):
            self.sampling_params = sampling_params
            for item in output if isinstance(output, list) else [output]:
                context.append_output(item)
                yield context

        serving._generate_with_builtin_tools = fake_generate
        request_fields.setdefault(
            "tools",
            [
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                }
            ],
        )
        request = ResponsesRequest(
            model="x",
            input="Weather?",
            stream=stream,
            store=False,
            **request_fields,
        )
        rendered = MessageProcessingResult(
            prompt="<assistant>",
            prompt_ids=[1, 2, 3],
            image_data=None,
            audio_data=None,
            video_data=None,
            modalities=[],
            stop=[],
        )

        async def respond():
            response = await serving.create_responses(request)
            if isinstance(response, ORJSONResponse):
                return response
            if stream:
                self.assertIsInstance(response, StreamingResponse)
                events = [event async for event in response]
                return event_payloads(events)[-1]["response"]
            return response.model_dump()

        with patch.object(
            serving, "_apply_conversation_template", return_value=rendered
        ):
            return asyncio.run(respond())

    def test_required_tool_json_is_parsed_under_delimited_template(self):
        """Required-tool JSON after the reasoning becomes a completed function
        call, also when it ends on the tool closer that detokenization keeps."""
        output = self._output(
            "<think>Check the forecast.</think>"
            '[{"name": "get_weather", "parameters": {"city": "Paris"}}]</call>',
            matched=7,
        )
        for stream in (False, True):
            with self.subTest(stream=stream):
                response = self._respond(stream, output=output, tool_choice="required")

                self.assertEqual(response["status"], "completed")
                self.assertEqual(
                    [item["type"] for item in response["output"]],
                    ["reasoning", "function_call"],
                )
                call = response["output"][1]
                self.assertEqual(call["name"], "get_weather")
                self.assertEqual(meteorjson.loads(call["arguments"]), {"city": "Paris"})

    def test_json_text_format_with_auto_tools_stays_message(self):
        """A JSON text format with automatic tools must return the JSON intact;
        template tool syntax inside its strings is never a function call."""
        payload = '{"example": "<call:get_weather>{}</call>"}'
        output = self._output(f"<think>Plan</think>{payload}", matched=2)
        for stream in (False, True):
            with self.subTest(stream=stream):
                response = self._respond(
                    stream,
                    output=output,
                    tool_choice="auto",
                    text={"format": {"type": "json_object"}},
                )

                self.assertEqual(response["status"], "completed")
                self.assertEqual(
                    [item["type"] for item in response["output"]],
                    ["reasoning", "message"],
                )
                self.assertEqual(response["output"][1]["content"][0]["text"], payload)

    def test_json_text_format_with_natively_required_tools_stays_message(self):
        """A required or named choice that a tool parser owns natively accepts a
        JSON text format; the JSON answer stays a message, never a tool call."""
        payload = '{"name": "get_weather", "parameters": {"city": "Paris"}}'
        output = self._output(f"<think>Plan</think>{payload}", matched=2)
        for tool_choice in ("required", {"type": "function", "name": "get_weather"}):
            with self.subTest(tool_choice=tool_choice):
                response = self._respond(
                    False,
                    output=output,
                    tool_call_parser="glm47",
                    tool_choice=tool_choice,
                    text={"format": {"type": "json_object"}},
                )

                self.assertEqual(response["status"], "completed")
                self.assertEqual(
                    [item["type"] for item in response["output"]],
                    ["reasoning", "message"],
                )
                self.assertEqual(response["output"][1]["content"][0]["text"], payload)

    def test_unconstrained_turns_take_the_template_grammar(self):
        """Under Beam's parser, a turn nothing else constrains takes the template's
        framing, opening with the reasoning."""
        self._respond(False, output=self._output(self._CALL, matched=7), **self._BEAM)
        params = self.sampling_params

        self.assertTrue(get_request_reasoning_in_grammar(params.get("custom_params")))
        grammar = Grammar.from_structural_tag(params["structural_tag"])
        call = '<call:get_weather>{"city": "Paris"}</call>'
        for text, expected in (
            ("<think>Plan</think>" + call, True),
            (call, False),
            ("<think>Plan</think><answer>Paris</answer>", True),
            ('<think>Plan</think><answer>{"a": 1}', True),
            ("Paris", False),
        ):
            with self.subTest(text=text):
                self.assertIs(_is_grammar_accept_string(grammar, text), expected)

    def test_call_ended_by_another_stop_token_is_complete(self):
        """A complete call ended by a stop token other than its closer must not be
        dropped."""
        output = self._output(self._CALL.removesuffix("</call>"), matched=2)
        for stream in (False, True):
            with self.subTest(stream=stream):
                response = self._respond(
                    stream, output=output, **self._BEAM, tool_choice="required"
                )

                self.assertEqual(
                    [item["type"] for item in response["output"]],
                    ["reasoning", "function_call"],
                )
                call = response["output"][1]
                self.assertEqual(meteorjson.loads(call["arguments"]), {"city": "Paris"})

    def test_automatic_call_needs_a_grammar_from_the_message_start(self):
        """A single automatic call must not go unenforced when output may skip the
        reasoning."""
        fields = {
            **self.TEMPLATE["fields"],
            "thinking": {"open_pattern": r"<think>\s*", "close": "</think>"},
        }
        self.TEMPLATE = {**self.TEMPLATE, "fields": fields}

        response = self._respond(
            False,
            output=self._output(self._CALL, matched=7),
            **self._BEAM,
            parallel_tool_calls=False,
        )

        self.assertEqual(response.status_code, 400)

    def test_json_answer_admits_only_declared_calls(self):
        """Before a JSON answer, the grammar must admit only calls to declared
        tools."""
        constraint = {"text": {"format": {"type": "json_object"}}}
        call = self._output(self._CALL, matched=7)
        answer = self._output(
            '<think>Check the forecast.</think><answer>{"a": 1}', matched=2
        )
        self._respond(
            False,
            output=answer,
            reasoning_parser="beam",
            tool_call_parser="response_template",
            **constraint,
        )
        grammar = Grammar.from_structural_tag(self.sampling_params["structural_tag"])
        self.assertTrue(_is_grammar_accept_string(grammar, call["text"]))
        self.assertFalse(
            _is_grammar_accept_string(
                grammar, call["text"].replace("get_weather", "delete_all")
            )
        )
        self.assertEqual(
            self._respond(
                False,
                output=answer,
                **self._BEAM,
                parallel_tool_calls=False,
                **constraint,
            ).status_code,
            400,
        )

    def test_kept_tool_closer_after_json_answer_is_trimmed_incrementally(self):
        """A kept tool closer must not leak into a JSON answer opened in an earlier
        increment."""
        make_serving()
        enter_override(
            self, get_context().override_server_args(incremental_streaming_output=True)
        )
        last = self._output(": 1}</call>", matched=7)
        first = {
            **last,
            "text": '<think>Check the forecast.</think><answer>{"a"',
            "meta_info": {**last["meta_info"], "finish_reason": None},
        }

        response = self._respond(
            True,
            output=[first, last],
            **self._BEAM,
            text={"format": {"type": "json_object"}},
        )

        message = response["output"][-1]
        self.assertEqual(message["type"], "message")
        self.assertEqual(message["content"][0]["text"], '{"a": 1}')

    def test_flat_tool_with_a_stray_function_field_is_served(self):
        """A tool field the parser does not read must not fail the response."""
        tool = {
            "type": "function",
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {}},
            "function": False,
        }
        output = self._output(
            "<think>Check the forecast.</think><answer>Sunny.", matched=2
        )
        response = self._respond(False, output=output, **self._BEAM, tools=[tool])

        self.assertEqual(response["output"][-1]["type"], "message")
        self.assertEqual(response["output"][-1]["content"][0]["text"], "Sunny.")

    def test_tool_markup_inside_an_answer_is_answer_data(self):
        """Tool markup inside a text or JSON answer must stay in the answer, never
        become a call, whether the opener arrives split or together with the
        answer and whether or not a reasoning parser separates the reasoning. A
        call instead of the answer stays a call."""
        reasoning = "<think>Check the forecast.</think>"
        markup = self._CALL.removeprefix(reasoning)
        payload = meteorjson.dumps({"note": markup}).decode()
        call = self._output(self._CALL, matched=7)
        text_answer = "A call looks like " + markup.removesuffix("</call>") + "."
        for answer, response_format, reasoning_parsers in (
            (text_answer, {}, ("beam", None)),
            # Without a reasoning parser, JSON output starts at the first token.
            (payload, {"text": {"format": {"type": "json_object"}}}, ("beam",)),
        ):
            text = reasoning + "<answer>" + answer
            whole = self._output(text, matched=2)
            cut = text.index("<answer>") + len("<ans")
            first = {
                **whole,
                "text": text[:cut],
                "meta_info": {**whole["meta_info"], "finish_reason": None},
            }
            split = [first, {**whole, "text": text[cut:]}]
            for reasoning_parser in reasoning_parsers:
                if reasoning_parser:
                    answered = [("reasoning", None), ("message", answer)]
                    called = [("reasoning", None), ("function_call", "get_weather")]
                else:
                    answered = [("message", text)]
                    called = [("message", reasoning), ("function_call", "get_weather")]
                for stream, output in (
                    (False, whole),
                    (True, whole),
                    (True, split),
                    (False, call),
                    (True, call),
                ):
                    with self.subTest(
                        answer=answer,
                        reasoning_parser=reasoning_parser,
                        stream=stream,
                        split=output is split,
                        call=output is call,
                    ):
                        if output is split:
                            make_serving()
                            enter_override(
                                self,
                                get_context().override_server_args(
                                    incremental_streaming_output=True
                                ),
                            )
                        response = self._respond(
                            stream,
                            output=output,
                            reasoning_parser=reasoning_parser,
                            tool_call_parser="beam",
                            **response_format,
                        )

                        self.assertEqual(
                            [
                                (
                                    item["type"],
                                    item["content"][0]["text"]
                                    if item["type"] == "message"
                                    else item.get("name"),
                                )
                                for item in response["output"]
                            ],
                            called if output is call else answered,
                        )


class InputItemNormalizationTestCase(CustomTestCase):
    def test_function_call_becomes_assistant_tool_call(self):
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_abc",
                "name": "lookup",
                "arguments": '{"key": "val"}',
                "status": "completed",
            }
        )
        self.assertEqual(
            normalized,
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"key": "val"}',
                        },
                    }
                ],
            },
        )

    def test_developer_role_becomes_labelled_system(self):
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {"role": "developer", "content": "Be terse."}
        )
        self.assertEqual(
            normalized,
            {"role": "system", "content": "Developer instructions:\nBe terse."},
        )

    def test_function_call_output_becomes_tool_message(self):
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": "42",
            }
        )
        self.assertEqual(
            normalized,
            {"role": "tool", "tool_call_id": "call_abc", "content": "42"},
        )

    def test_web_search_call_renders_nothing(self):
        """A replayed hosted search carries no results; every action shape,
        status and a missing action are accepted and dropped."""
        for action in (
            {
                "type": "search",
                "query": "paris weather",
                "queries": ["paris weather", "paris forecast"],
                "sources": [{"type": "url", "url": "https://example.com/paris"}],
            },
            {"type": "open_page", "url": "https://example.com/paris"},
            {
                "type": "find_in_page",
                "url": "https://example.com/paris",
                "pattern": "sunny",
            },
            None,
        ):
            for status in ("completed", "failed"):
                item = {"type": "web_search_call", "id": "ws_1", "status": status}
                if action is not None:
                    item["action"] = action
                with self.subTest(action=action, status=status):
                    self.assertIsNone(
                        OpenAIServingResponses._normalize_response_message_for_chat(
                            item
                        )
                    )

    def test_other_hosted_tool_items_raise(self):
        """Hosted tool items other than web_search_call stay rejected."""
        for item_type in (
            "file_search_call",
            "code_interpreter_call",
            "image_generation_call",
            "computer_call",
            "computer_call_output",
            "mcp_list_tools",
            "mcp_call",
            "mcp_approval_request",
            "mcp_approval_response",
            "local_shell_call",
            "local_shell_call_output",
            "item_reference",
        ):
            with self.subTest(item_type=item_type):
                with self.assertRaisesRegex(
                    ValueError,
                    f"Unsupported Responses API input item type: '{item_type}'",
                ):
                    OpenAIServingResponses._normalize_response_message_for_chat(
                        {"type": item_type, "id": "x_1"}
                    )

    def test_function_call_output_keeps_media_parts(self):
        video = {"type": "video_url", "video_url": {"url": "https://x/clip.mp4"}}
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": [
                    {"type": "input_text", "text": "Screenshot captured."},
                    {"type": "input_image", "image_url": "data:image/png;base64,AA"},
                    video,
                ],
            }
        )

        ChatCompletionMessageGenericParam(**normalized)
        self.assertEqual(
            normalized["content"],
            [
                {"type": "text", "text": "Screenshot captured."},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA", "detail": "auto"},
                },
                video,
            ],
        )

    def test_function_call_output_with_image_drops_parts_chat_rejects(self):
        image = {"type": "input_image", "image_url": "data:image/png;base64,AA"}
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": [
                    {"type": "input_text", "text": "Page 1 preview."},
                    {
                        "type": "input_file",
                        "file_data": "data:application/pdf;base64,JVBE",
                        "filename": "report.pdf",
                    },
                    {"type": "input_image", "file_id": "file-123"},
                    {"type": "refusal", "refusal": "no"},
                    {"note": "untyped"},
                    {"type": "tool_reference"},
                    image,
                ],
            }
        )

        ChatCompletionMessageGenericParam(**normalized)
        self.assertEqual(
            normalized["content"],
            [
                {"type": "text", "text": "Page 1 preview."},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA", "detail": "auto"},
                },
            ],
        )

    def test_function_call_output_with_only_a_file_id_image_is_rejected(self):
        file_id_image = {"type": "input_image", "file_id": "file-123"}
        for output in [
            [file_id_image],
            [file_id_image, {"type": "input_text", "text": ""}],
        ]:
            with self.subTest(output=output):
                with self.assertRaises(_MediaInputValidationError):
                    OpenAIServingResponses._normalize_response_message_for_chat(
                        {
                            "type": "function_call_output",
                            "call_id": "call_abc",
                            "output": output,
                        }
                    )

        kept = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": [{"type": "input_text", "text": "No screen."}, file_id_image],
            }
        )
        self.assertEqual(kept["content"], [{"type": "text", "text": "No screen."}])

    def test_function_call_output_image_flattens_on_a_text_only_model(self):
        request = ResponsesRequest(
            model="m",
            input=[
                {"type": "message", "role": "user", "content": "Take a screenshot."},
                {
                    "type": "function_call",
                    "call_id": "call_abc",
                    "name": "screenshot",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_abc",
                    "output": [
                        {"type": "input_text", "text": "Screenshot captured."},
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,AA",
                        },
                    ],
                },
            ],
        )

        # Media validation would turn a kept image into a 400 on this model.
        messages = make_serving(is_multimodal=False)._construct_input_messages(request)
        self.assertEqual(messages[-1]["content"], "Screenshot captured.")

    def test_function_call_output_with_a_malformed_image_url_fails_validation(self):
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": [{"type": "image_url", "image_url": ["data:,"]}],
            }
        )

        # Chat validation turns this into a 400; a crash here would be a 500.
        with self.assertRaises(ValidationError):
            ChatCompletionMessageGenericParam(**normalized)

    def test_tool_output_image_keeps_its_slot_before_a_user_image(self):
        template = (
            Path(__file__).resolve().parents[5]
            / "examples/chat_template/tool_chat_template_llama4_pythonic.jinja"
        ).read_text()
        screenshot, photo = "data:image/png;base64,AA", "data:image/png;base64,BB"
        items = [
            {"type": "message", "role": "user", "content": "Take a screenshot."},
            {
                "type": "function_call",
                "call_id": "call_abc",
                "name": "screenshot",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": [
                    {"type": "input_text", "text": "Screenshot captured."},
                    {"type": "input_image", "image_url": screenshot},
                ],
            },
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Compare it with my photo."},
                    {"type": "input_image", "image_url": photo},
                ],
            },
        ]
        content_format = detect_jinja_template_content_format(template)
        image_data = []
        messages = [
            process_content_for_template_format(
                OpenAIServingResponses._normalize_response_message_for_chat(item),
                content_format,
                image_data,
                [],
                [],
                [],
            )
            for item in items
        ]
        prompt = _compile_jinja_template(template).render(
            messages=messages, bos_token="", add_generation_prompt=True
        )

        # The loader fills placeholders with image_data in order, so the n-th
        # <|image|> must sit in the turn that carried the n-th image.
        placeholder_turns = [
            chunk.rsplit("<|header_start|>", 1)[1].split("<|header_end|>")[0]
            for chunk in prompt.split("<|image|>")[:-1]
        ]
        self.assertEqual(placeholder_turns, ["ipython", "user"])
        self.assertEqual([image.url for image in image_data], [screenshot, photo])


class ReplayedWebSearchCallTestCase(CustomTestCase):
    """History replayed from a hosted-search turn must not 400 on either
    transport, and the search item must not reach the prompt."""

    _TURN = [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "Search first."}],
        },
        {
            "type": "web_search_call",
            "id": "ws_1",
            "status": "completed",
            "action": {
                "type": "search",
                "query": "paris weather",
                "queries": ["paris weather"],
                "sources": [{"type": "url", "url": "https://example.com/paris"}],
            },
        },
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Sunny.", "annotations": []}],
        },
        {"role": "user", "content": "And tomorrow?"},
    ]

    def setUp(self):
        reset_context()
        self.serving = make_serving()
        self.serving.use_harmony = False
        self.serving.default_chat_template_kwargs = {}
        self.serving.template_manager.chat_template_name = None
        self.serving.template_manager.jinja_template_content_format = "string"
        self.serving.reasoning_parser = None
        self.serving.tool_call_parser = None

    def tearDown(self):
        reset_context()

    def _rendered_messages(self, items, *, stream):
        rendered = []

        def apply_chat_template(messages, **kwargs):
            rendered.append(deepcopy(messages))
            return [1, 2, 3]

        self.serving.tokenizer_manager.tokenizer.apply_chat_template = Mock(
            side_effect=apply_chat_template
        )

        async def generate(*args, **kwargs):
            yield engine_chunk("ok", finish=True)

        self.serving.tokenizer_manager.generate_request = generate

        async def run():
            result = await self.serving.create_responses(
                ResponsesRequest(model="x", input=items, stream=stream, store=False)
            )
            if stream:
                self.assertIsInstance(result, StreamingResponse)
                events = event_payloads(
                    await collect_stream_events(result.body_iterator)
                )
                self.assertEqual(events[-1]["type"], "response.completed")
            else:
                self.assertIsInstance(result, ResponsesResponse)
                self.assertEqual(result.status, "completed")

        asyncio.run(run())
        self.assertTrue(rendered)
        return rendered[-1]

    def test_replayed_web_search_call_is_accepted_and_renders_nothing(self):
        without_search = [
            item for item in self._TURN if item.get("type") != "web_search_call"
        ]
        for stream in (False, True):
            with self.subTest(stream=stream):
                messages = self._rendered_messages(self._TURN, stream=stream)
                self.assertEqual(
                    messages, self._rendered_messages(without_search, stream=stream)
                )
                # Reasoning and answer still render as one assistant turn.
                self.assertEqual(
                    [m["role"] for m in messages], ["user", "assistant", "user"]
                )
                self.assertNotIn("paris weather", repr(messages))


class NamelessToolCallInputTestCase(CustomTestCase):
    """A replayed tool call without a name is a bounded 400, not a 500 or a
    Pydantic dump that echoes the input."""

    NAMES = {"missing": None, "null": None, "empty": "", "blank": "   "}

    def _item(self, item_type, label):
        item = {"type": item_type, "call_id": "call_1", "status": "completed"}
        if item_type == "function_call":
            item["arguments"] = '{"secret": "' + "A" * 4096 + '"}'
        else:
            item["input"] = "A" * 4096
        if label != "missing":
            item["name"] = self.NAMES[label]
        return item

    def _create(self, input_items):
        serving = make_serving()
        request = ResponsesRequest(model="x", input=input_items, store=False)
        with patch(
            "sglang.srt.entrypoints.openai.serving_responses.logger"
        ) as mock_logger:
            response = asyncio.run(serving.create_responses(request))
        mock_logger.exception.assert_not_called()
        serving.tokenizer_manager.generate_request.assert_not_called()
        return response

    def _assert_clean_400(self, response, expected):
        self.assertEqual(response.status_code, 400)
        message = meteorjson.loads(response.body)["error"]["message"]
        self.assertIn(expected, message)
        for leaked in ("errors.pydantic.dev", "input_value", "AAAA", " None"):
            self.assertNotIn(leaked, message)

    def test_nameless_tool_call_items_rejected(self):
        for item_type in ("function_call", "custom_tool_call"):
            for label in self.NAMES:
                with self.subTest(item_type=item_type, case=label):
                    response = self._create(
                        [
                            {"role": "user", "content": "hi"},
                            self._item(item_type, label),
                        ]
                    )
                    self._assert_clean_400(
                        response,
                        f"input {item_type} item: 'name' must be a non-empty string.",
                    )

    def test_nameless_raw_assistant_tool_call_rejected(self):
        response = self._create(
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "   ", "arguments": "{}"},
                        }
                    ],
                },
            ]
        )
        self._assert_clean_400(
            response, "tool_calls[0].function.name must be a non-empty string."
        )


class FullResponseUsageTestCase(CustomTestCase):
    def test_full_response_uses_dict_meta_info_for_usage(self):
        serving = make_serving()
        context = SimpleContext()
        context.last_output = {
            "text": "done",
            "meta_info": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "cached_tokens": 3,
                "reasoning_tokens": 2,
            },
        }
        request = ResponsesRequest(
            model="x", input="hello", request_id="resp_usage", store=False
        )
        metadata = RequestResponseMetadata(request_id=request.request_id)

        async def empty_generator():
            for _ in ():
                yield None

        response = asyncio.run(
            serving.responses_full_generator(
                request,
                sampling_params={},
                result_generator=empty_generator(),
                context=context,
                model_name="x",
                tokenizer=serving.tokenizer_manager.tokenizer,
                request_metadata=metadata,
                created_time=123,
                require_reasoning=False,
            )
        )

        self.assertEqual(response.usage.prompt_tokens, 11)
        self.assertEqual(response.usage.completion_tokens, 7)
        self.assertEqual(response.usage.completion_tokens_details.reasoning_tokens, 2)
        self.assertEqual(metadata.final_usage_info, response.usage)


class MultimodalRequestTestCase(CustomTestCase):
    def test_text_only_create_responses_rejects_media_before_generation(self):
        serving = make_serving()
        serving._process_messages = Mock()
        request = ResponsesRequest(
            model="x",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "describe it"},
                        {
                            "type": "input_image",
                            "image_url": "http://example.com/cat.png",
                        },
                    ],
                }
            ],
            store=False,
        )

        response = asyncio.run(serving.create_responses(request))

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"received unsupported content type 'image_url'", response.body)
        serving._process_messages.assert_not_called()
        serving.tokenizer_manager.generate_request.assert_not_called()

    def test_multimodal_create_responses_sends_text_and_media_to_engine(self):
        serving = make_serving(is_multimodal=True)
        captured = {}

        serving._process_messages = Mock(
            return_value=MessageProcessingResult(
                prompt="rendered multimodal prompt",
                prompt_ids=[9, 9, 9],
                image_data=["http://example.com/cat.png"],
                audio_data=None,
                video_data=None,
                modalities=["image"],
                stop=[],
            )
        )

        async def fake_generate(
            request_id,
            request_prompt,
            adapted_request,
            sampling_params,
            context,
            **kwargs,
        ):
            captured["request_prompt"] = request_prompt
            captured["adapted_request"] = adapted_request
            context.append_output(
                {
                    "text": "looks like a cat",
                    "meta_info": {
                        "prompt_tokens": 5,
                        "completion_tokens": 4,
                        "cached_tokens": 0,
                    },
                }
            )
            yield context

        serving._generate_with_builtin_tools = fake_generate
        request = ResponsesRequest(
            model="x",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "describe it"},
                        {
                            "type": "input_image",
                            "image_url": "http://example.com/cat.png",
                        },
                    ],
                }
            ],
            request_id="resp_mm",
            store=False,
        )

        response = asyncio.run(serving.create_responses(request))

        self.assertEqual(response.status, "completed")
        self.assertEqual(captured["request_prompt"], "rendered multimodal prompt")
        self.assertEqual(captured["adapted_request"].text, "rendered multimodal prompt")
        self.assertIsNone(captured["adapted_request"].input_ids)
        self.assertEqual(
            captured["adapted_request"].image_data, ["http://example.com/cat.png"]
        )
        self.assertEqual(captured["adapted_request"].modalities, ["image"])

    def test_input_image_detail_original_is_accepted(self):
        """An input_image with detail "original" used to get a 400 once converted
        to a chat image part; an unknown detail must still 400 before generation."""
        serving = make_serving(is_multimodal=True)
        seen_details = []

        def fake_process(chat_request, is_multimodal, **_):
            seen_details.append(chat_request.messages[0].content[1].image_url.detail)
            return MessageProcessingResult(
                prompt="rendered multimodal prompt",
                prompt_ids=[9, 9, 9],
                image_data=["http://example.com/cat.png"],
                audio_data=None,
                video_data=None,
                modalities=["image"],
                stop=[],
            )

        serving._process_messages = Mock(side_effect=fake_process)

        def request_with(detail):
            return ResponsesRequest(
                model="x",
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "describe it"},
                            {
                                "type": "input_image",
                                "image_url": "http://example.com/cat.png",
                                "detail": detail,
                            },
                        ],
                    }
                ],
                store=False,
            )

        asyncio.run(
            serving._make_request(
                request_with("original"), None, serving.tokenizer_manager.tokenizer
            )
        )
        self.assertEqual(seen_details, ["original"])

        response = asyncio.run(serving.create_responses(request_with("foo")))
        self.assertEqual(response.status_code, 400)
        self.assertEqual(seen_details, ["original"])
        serving.tokenizer_manager.generate_request.assert_not_called()

    def test_multimodal_token_first_specs_route_through_prompt_ids(self):
        """Bug regression: token-first encoders leave prompt == "" with
        non-empty prompt_ids; forwarding the empty text 400s in
        _tokenize_texts, so the multimodal branch must forward prompt_ids."""
        for spec in ("inkling", "kimi_k3"):
            with self.subTest(spec=spec):
                serving = make_serving(is_multimodal=True)
                serving.chat_encoding_spec = spec
                serving._process_messages = Mock(
                    return_value=MessageProcessingResult(
                        prompt="",
                        prompt_ids=[4, 5, 6],
                        image_data=None,
                        audio_data=None,
                        video_data=None,
                        modalities=[],
                        stop=[],
                    )
                )
                request = ResponsesRequest(model="x", input="hi", store=False)

                _, request_prompts, engine_prompts, _ = asyncio.run(
                    serving._make_request(
                        request, None, serving.tokenizer_manager.tokenizer
                    )
                )

                self.assertEqual(engine_prompts, [[4, 5, 6]])
                self.assertEqual(request_prompts, [[4, 5, 6]])


class OutputItemsTestCase(CustomTestCase):
    def setUp(self):
        # qwen3_coder is the default for this class; the one no-native-parser
        # case overrides it.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.serving = make_serving()
        self.serving.tool_call_parser = "qwen3_coder"

    def _function_tool_request(self):
        return ResponsesRequest(
            model="x",
            input="weather?",
            store=False,
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object"},
                }
            ],
        )

    def test_function_tool_call_extracted_via_parser(self):
        serving = self.serving
        fake_call = ToolCallItem(
            tool_index=0, name="get_weather", parameters='{"city": "Beijing"}'
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_responses.FunctionCallParser"
        ) as parser_cls:
            instance = parser_cls.return_value
            instance.has_tool_call.return_value = True
            instance.parse_non_stream.return_value = ("trailing text", [fake_call])
            output_items = serving._make_response_output_items(
                self._function_tool_request(),
                "raw model output with <tool_call>",
                tokenizer=Mock(),
                require_reasoning=False,
            )

        tool_calls = [
            item for item in output_items if isinstance(item, ResponseFunctionToolCall)
        ]
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0].name, "get_weather")
        self.assertEqual(tool_calls[0].arguments, '{"city": "Beijing"}')

        message_items = [
            item for item in output_items if isinstance(item, ResponseOutputMessage)
        ]
        self.assertEqual(len(message_items), 1)
        self.assertEqual(message_items[0].content[0].text, "trailing text")

    def test_prose_emitted_before_tool_call_item(self):
        serving = self.serving
        fake_call = ToolCallItem(
            tool_index=0, name="get_weather", parameters='{"city": "Beijing"}'
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_responses.FunctionCallParser"
        ) as parser_cls:
            instance = parser_cls.return_value
            instance.has_tool_call.return_value = True
            instance.parse_non_stream.return_value = (
                "I'll check the weather.",
                [fake_call],
            )
            output_items = serving._make_response_output_items(
                self._function_tool_request(),
                "raw model output",
                tokenizer=Mock(),
                require_reasoning=False,
            )

        types = [type(item).__name__ for item in output_items]
        self.assertEqual(types, ["ResponseOutputMessage", "ResponseFunctionToolCall"])
        self.assertEqual(output_items[0].phase, "commentary")

    def test_required_tool_choice_parses_json_array_without_native_parser(self):
        serving = self.serving
        serving.tool_call_parser = None
        request = ResponsesRequest(
            model="x",
            input="hi",
            tool_choice="required",
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object"},
                }
            ],
            store=False,
        )
        raw = '[{"name": "get_weather", "parameters": {"city": "Beijing"}}]'

        output_items = serving._make_response_output_items(
            request, raw, tokenizer=Mock(), require_reasoning=False
        )

        tool_calls = [
            item for item in output_items if isinstance(item, ResponseFunctionToolCall)
        ]
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0].name, "get_weather")
        self.assertEqual(tool_calls[0].arguments, '{"city": "Beijing"}')
        self.assertEqual(
            [item for item in output_items if isinstance(item, ResponseOutputMessage)],
            [],
        )

    def test_required_tool_choice_skips_json_fallback_for_native_parser(self):
        """muse reports parses_required_natively, so required output must not
        be pushed through the meteorjson JSON-array fallback (mirrors chat)."""
        serving = self.serving
        serving.tool_call_parser = "muse"
        request = ResponsesRequest(
            model="x",
            input="hi",
            tool_choice="required",
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object"},
                }
            ],
            store=False,
        )
        raw = '[{"name": "get_weather", "parameters": {"city": "Beijing"}}]'

        output_items = serving._make_response_output_items(
            request, raw, tokenizer=Mock(), require_reasoning=False
        )

        self.assertEqual(
            [
                item
                for item in output_items
                if isinstance(item, ResponseFunctionToolCall)
            ],
            [],
        )
        message_items = [
            item for item in output_items if isinstance(item, ResponseOutputMessage)
        ]
        self.assertEqual(len(message_items), 1)
        self.assertEqual(message_items[0].content[0].text, raw)

    def test_no_tool_call_extraction_when_tool_choice_none(self):
        serving = self.serving
        request = ResponsesRequest(
            model="x",
            input="hi",
            store=False,
            tool_choice="none",
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object"},
                }
            ],
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_responses.FunctionCallParser"
        ) as parser_cls:
            output_items = serving._make_response_output_items(
                request,
                "just a plain answer",
                tokenizer=Mock(),
                require_reasoning=False,
            )
            parser_cls.assert_not_called()

        self.assertEqual(len(output_items), 1)
        self.assertIsInstance(output_items[0], ResponseOutputMessage)

    def test_k2_output_parser_reuses_effective_template_effort(self):
        from sglang.srt.entrypoints.openai.protocol import (
            ChatCompletionRequest,
            TokenizeRequest,
        )
        from sglang.srt.entrypoints.openai.serving_tokenize import OpenAIServingTokenize

        serving = self.serving
        serving.reasoning_parser = "k2_horizon"
        serving.template_manager.chat_template_name = None
        tokenizer = serving.tokenizer_manager.tokenizer
        tokenizer.apply_chat_template.return_value = [4, 5, 6]
        tokenize = OpenAIServingTokenize.__new__(OpenAIServingTokenize)
        tokenize.chat_serving = serving
        tokenize.tokenizer_manager = serving.tokenizer_manager

        low = {"reasoning_effort": "low"}
        for defaults, template_kwargs, native_effort in (
            (low, {}, "medium"),
            (low, {"reasoning_effort": None}, "medium"),
            ({}, low, None),
            ({"reasoning_effort": "high"}, low, "medium"),
        ):
            with self.subTest(defaults=defaults, template_kwargs=template_kwargs):
                serving.default_chat_template_kwargs = defaults
                request = ResponsesRequest(
                    model="IFM/K2-Horizon-7B",
                    input="hi",
                    chat_template_kwargs=template_kwargs,
                    reasoning={"effort": native_effort} if native_effort else None,
                    store=False,
                )

                asyncio.run(serving._make_request(request, None, tokenizer))

                render_call = tokenizer.apply_chat_template.call_args
                self.assertEqual(render_call.kwargs["reasoning_effort"], "low")
                output_items = serving._make_response_output_items(
                    request,
                    "work</ifm|think_faster>\nanswer",
                    tokenizer=tokenizer,
                    require_reasoning=True,
                )
                self.assertEqual(output_items[0].content[0].text, "work")
                self.assertEqual(output_items[1].content[0].text, "\nanswer")

                chat_fields = dict(
                    model="x",
                    messages=[{"role": "user", "content": "hi"}],
                    chat_template_kwargs=template_kwargs,
                    reasoning_effort=native_effort,
                )
                for prepare, request_type in (
                    (serving._convert_to_internal_request, ChatCompletionRequest),
                    (
                        lambda req: asyncio.run(tokenize._tokenize_chat_request(req)),
                        TokenizeRequest,
                    ),
                ):
                    tokenizer.apply_chat_template.reset_mock()
                    prepare(request_type(**chat_fields))
                    self.assertEqual(
                        tokenizer.apply_chat_template.call_args.kwargs[
                            "reasoning_effort"
                        ],
                        "low",
                    )

    def test_qwen4_thinking_and_error_store(self):
        srv, act = self.serving, Mock(return_value="p")
        srv.uses_qwen4_thinking_kwargs = srv.enable_response_store = True
        srv.tool_call_parser, srv.template_manager.chat_template_name = "qwen4", None
        srv.default_chat_template_kwargs = {"reasoning_effort": "low"}
        tok = Mock(chat_template="t", apply_chat_template=act)
        tok.encode, srv.tokenizer_manager.tokenizer = (lambda *_, **__: [1]), tok
        r = ResponsesRequest(model="m", input="hi", reasoning={"summary": "auto"})
        asyncio.run(srv._make_request(r, None, tok))
        eff = act.call_args.kwargs["reasoning_effort"]
        srv.uses_qwen4_thinking_kwargs, srv.default_chat_template_kwargs = False, {}
        asyncio.run(srv._make_request(r, None, tok))
        req, ls = self._function_tool_request(), srv.response_store
        req.stream, req.store, rid = True, True, req.request_id
        c = engine_chunk("<tool_call>\n<function=get_weather>\n<parameter=c>", finish=1)
        evs = event_payloads(StreamFixture(srv, req).run([c]))
        err = (evs[-1]["response"]["error"]["code"], ls[rid].status)
        lv = ResponsesResponse.from_request(req, {}, "m", 1, [], "in_progress", None)
        ls[rid] = lv
        StreamFixture(srv, req).run([c])
        for inp, out in (("first", "A"), ("second", "B")):
            rr = ResponsesRequest(request_id="rep", model="m", input=inp, stream=True)
            srv._store_history(rr, [])
            StreamFixture(srv, rr).run([engine_chunk(out, finish=True)])
        fup = ResponsesRequest(model="m", previous_response_id="rep", input="next")
        h = [m["content"] for m in srv._construct_input_messages(fup)]
        q = "<tool_call>\n<function=get_weather>\n<parameter=c>P</parameter></think>OK"
        req._inline_reasoning_open = True
        ns = srv._make_response_output_items(req, q, tok, require_reasoning=False)[0]
        ch = [engine_chunk(q[:-6]), engine_chunk(q, finish=True)]
        st = event_payloads(StreamFixture(srv, req).run(ch))[-1]["response"]
        t1, t2 = ns.content[0].text, st["output"][0]["content"][0]["text"]
        got = (eff, act.call_args.kwargs["enable_thinking"], *err, ls[rid], t1, t2)
        self.assertEqual(got, ("low", True, "incomplete_tool_call", "failed", lv, q, q))
        self.assertEqual(h, ["second", [{"type": "text", "text": "B"}], "next"])


class InklingOutputItemsTestCase(CustomTestCase):
    """Inkling output items come from sampled token IDs in both response modes."""

    def setUp(self):
        self.serving = make_serving()
        self.serving.tokenizer_manager.tokenizer = None
        self.serving.chat_encoding_spec = "inkling"
        self.serving.reasoning_parser = self.serving.tool_call_parser = "inkling"
        self.serving._encoding_adapter = self.serving._build_chat_encoding_adapter()
        self.request = ResponsesRequest(
            model="x",
            input="weather?",
            stream=True,
            store=False,
            tools=[
                {
                    "type": "function",
                    "name": "weather",
                    "parameters": {"type": "object"},
                }
            ],
        )

    @staticmethod
    def _output_ids() -> list[int]:
        from sglang.srt.parser.inkling_renderer import load_tml_renderers

        tokenizer = load_tml_renderers().tokenizer
        special, text = tokenizer.encode_special, tokenizer.encode_ordinary
        return [
            special("message_model"),
            special("content_thinking"),
            *text("plan"),
            special("end_message"),
            special("message_model"),
            special("content_text"),
            *text("see <|end_message|> here"),
            special("end_message"),
            special("message_model"),
            *text("weather"),
            special("content_invoke_tool_json"),
            *text('{"name":"weather","args":{"city":"SF"}}'),
            special("end_message"),
            special("content_model_end_sampling"),
        ]

    @staticmethod
    def _summary(items: list[dict]) -> list[tuple]:
        summary = []
        for item in items:
            if item["type"] == "function_call":
                summary.append((item["name"], meteorjson.loads(item["arguments"])))
            else:
                summary.append((item["type"], item["content"][0]["text"]))
        return summary

    def test_stream_and_non_stream_items_match(self):
        output_ids = self._output_ids()
        finish = {"type": "stop", "matched": output_ids[-1]}
        expected = [
            ("reasoning", "plan"),
            ("message", "see <|end_message|> here"),
            ("weather", {"city": "SF"}),
        ]
        items = self.serving._make_response_output_items(
            self.request,
            "",
            Mock(),
            require_reasoning=False,
            output_ids=output_ids,
            finish_reason=finish,
        )
        self.assertEqual(self._summary([i.model_dump() for i in items]), expected)

        for split in (3, len(output_ids) // 2, len(output_ids) - 2):
            with self.subTest(split=split):
                chunks = []
                for ids, finish_reason in (
                    (output_ids[:split], None),
                    (output_ids, finish),
                ):
                    chunk = engine_chunk("", len(ids))
                    chunk["output_ids"] = ids
                    chunk["meta_info"]["finish_reason"] = finish_reason
                    chunks.append(chunk)
                events = StreamFixture(self.serving, self.request).run(chunks)
                output = event_payloads(events)[-1]["response"]["output"]
                self.assertEqual(self._summary(output), expected)

    def test_required_tool_choice_parses_json_array_without_native_parser(self):
        """With only the Inkling reasoning parser, required/named tool output is
        the generic JSON array and must still become function_call items."""
        from sglang.srt.parser.inkling_renderer import load_tml_renderers

        self.serving.tool_call_parser = None
        self.serving._encoding_adapter = self.serving._build_chat_encoding_adapter()
        tokenizer = load_tml_renderers().tokenizer
        special, text = tokenizer.encode_special, tokenizer.encode_ordinary
        thinking = [
            special("message_model"),
            special("content_thinking"),
            *text("plan"),
            special("end_message"),
        ]
        calls = text(
            '[{"name": "weather", "parameters": {"city": "SF"}}, '
            '{"name": "weather", "parameters": {"city": "NYC"}}]'
        )
        eos = special("content_model_end_sampling")
        # Headerless after thinking, or framed as a text message as the Inkling
        # constraint frame samples it.
        shapes = {
            "headerless": [*thinking, *calls, eos],
            "framed": [
                *thinking,
                special("message_model"),
                special("content_text"),
                *calls,
                special("end_message"),
                eos,
            ],
        }
        expected = [
            ("reasoning", "plan"),
            ("weather", {"city": "SF"}),
            ("weather", {"city": "NYC"}),
        ]

        for shape, output_ids in shapes.items():
            finish = {"type": "stop", "matched": eos}
            # Engine chunks may batch tokens; arguments must not depend on where
            # the JSON payload is split, including a final stop-only chunk.
            chunkings = {
                "per_token": list(range(1, len(output_ids) + 1)),
                "stop_only_last_chunk": [len(output_ids) - 1, len(output_ids)],
                "single_terminal_chunk": [len(output_ids)],
            }
            for tool_choice in ("required", {"type": "function", "name": "weather"}):
                request = self.request.model_copy(update={"tool_choice": tool_choice})
                with self.subTest(shape=shape, tool_choice=tool_choice, stream=False):
                    items = self.serving._make_response_output_items(
                        request,
                        "",
                        Mock(),
                        require_reasoning=False,
                        output_ids=output_ids,
                        finish_reason=finish,
                    )
                    self.assertEqual(
                        self._summary([i.model_dump() for i in items]), expected
                    )
                for chunking, ends in chunkings.items():
                    with self.subTest(
                        shape=shape, tool_choice=tool_choice, stream=chunking
                    ):
                        chunks = []
                        for end in ends:
                            chunk = engine_chunk("", end)
                            chunk["output_ids"] = output_ids[:end]
                            chunk["meta_info"]["finish_reason"] = (
                                finish if end == len(output_ids) else None
                            )
                            chunks.append(chunk)
                        events = StreamFixture(self.serving, request).run(chunks)
                        output = event_payloads(events)[-1]["response"]["output"]
                        self.assertEqual(self._summary(output), expected)


class ChatEncodingAdapterDispatchTestCase(CustomTestCase):
    @staticmethod
    def _hooks():
        from sglang.srt.entrypoints.openai import chat_encoding_adapters

        return chat_encoding_adapters.ChatOutputHooks(
            thinking_requested=Mock(),
            tool_call_parsing_active=Mock(),
            history_tool_calls_count=Mock(),
            tool_call_id=Mock(),
            effective_tools=Mock(),
            split_assistant_prefix=Mock(),
            append_assistant_prefix=Mock(),
        )

    def test_only_a_selected_inkling_encoding_requires_tml_renderers(self):
        """Serving another model must not need tml-renderers, while selecting
        Inkling must still fail at construction when it is missing."""
        from sglang.srt.entrypoints.openai import chat_encoding_adapters
        from sglang.srt.parser.inkling_renderer import load_tml_renderers

        load_tml_renderers.cache_clear()
        self.addCleanup(load_tml_renderers.cache_clear)

        def ctx(encoding):
            return chat_encoding_adapters.ChatEncodingAdapterContext(
                chat_encoding_spec=encoding,
                tokenizer=None,
                reasoning_parser="inkling",
                tool_call_parser="inkling",
                chat_hooks=self._hooks(),
                hf_config=SimpleNamespace(model_type="kimi_k3"),
                model_path="model",
                revision=None,
            )

        with patch.dict(sys.modules, {"tml_renderers": None}):
            self.assertIsNone(
                chat_encoding_adapters.build_chat_encoding_adapter(ctx("dsv32"))
            )
            self.assertIsNotNone(
                chat_encoding_adapters.build_chat_encoding_adapter(ctx("kimi_k3"))
            )
            with self.assertRaises(ImportError):
                chat_encoding_adapters.build_chat_encoding_adapter(ctx("inkling"))

    def test_inkling_parser_cannot_be_mixed_with_another_parser(self):
        from sglang.srt.entrypoints.openai.serving_inkling import (
            InklingChatEncodingAdapter,
        )

        for reasoning_parser, tool_call_parser in (
            ("inkling", "qwen"),
            ("qwen3", "inkling"),
        ):
            with self.subTest(reasoning=reasoning_parser, tool=tool_call_parser):
                with self.assertRaises(ValueError):
                    InklingChatEncodingAdapter(
                        tokenizer=None,
                        reasoning_parser=reasoning_parser,
                        tool_call_parser=tool_call_parser,
                        chat_hooks=self._hooks(),
                    )
        for reasoning_parser, tool_call_parser in (("inkling", None), (None, None)):
            with self.subTest(reasoning=reasoning_parser, tool=tool_call_parser):
                InklingChatEncodingAdapter(
                    tokenizer=None,
                    reasoning_parser=reasoning_parser,
                    tool_call_parser=tool_call_parser,
                    chat_hooks=self._hooks(),
                )

    def test_inkling_adapter_rejects_a_served_tokenizer_with_other_ids(self):
        """The served tokenizer detokenizes and matches stops, while prompts and
        outputs go through tml-renderers; a vocabulary that differs must fail boot."""
        from sglang.srt.entrypoints.openai.serving_inkling import (
            InklingChatEncodingAdapter,
        )
        from sglang.srt.parser.inkling_renderer import load_tml_renderers

        tml = load_tml_renderers().tokenizer

        def served(shift_token=None, ordinary=tml.encode_ordinary):
            # Only encode(), as on the tiktoken tokenizer wrapper.
            def encode(text, add_special_tokens):
                if text.startswith("<|") and text.endswith("|>"):
                    return [tml.encode_special(text[2:-2]) + (text == shift_token)]
                return list(ordinary(text))

            return SimpleNamespace(encode=encode)

        build = functools.partial(
            InklingChatEncodingAdapter,
            reasoning_parser="inkling",
            tool_call_parser="inkling",
            chat_hooks=self._hooks(),
        )
        build(tokenizer=served())
        with self.assertRaisesRegex(ValueError, "<\\|end_message\\|>"):
            build(tokenizer=served(shift_token="<|end_message|>"))
        with self.assertRaisesRegex(ValueError, "ordinary text"):
            build(tokenizer=served(ordinary=lambda text: tml.encode_ordinary(text)[1:]))

    def test_responses_adapter_hooks_belong_to_the_handler(self):
        """The Responses handler reuses the adapter from its base init; its
        chat hooks must belong to that handler, not to another instance."""
        from sglang.srt.entrypoints.openai import (
            chat_encoding_adapters,
            serving_inkling,
        )
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat

        with (
            patch.object(
                OpenAIServingChat, "_resolve_chat_encoding_spec", return_value="inkling"
            ),
            patch.object(serving_inkling, "check_served_tokenizer"),
            patch.object(
                chat_encoding_adapters,
                "build_chat_encoding_adapter",
                wraps=chat_encoding_adapters.build_chat_encoding_adapter,
            ) as build,
        ):
            serving = make_serving()

        hooks = build.call_args.args[0].chat_hooks
        self.assertIs(hooks.tool_call_id.__self__, serving)
        self.assertIsNotNone(serving._encoding_adapter)


class HarmonyResponsesTestCase(CustomTestCase):
    def test_developer_message_skips_unsupported_tool_types(self):
        from sglang.srt.entrypoints.harmony_utils import get_developer_message
        from sglang.srt.entrypoints.openai.protocol import ResponseTool

        tools = [
            ResponseTool(
                type="function",
                name="get_weather",
                description="Look up weather.",
                parameters={"type": "object"},
            ),
            ResponseTool(type="web_search"),
            ResponseTool(type="namespace", name="codex"),
            ResponseTool(type="mcp"),
        ]
        msg = get_developer_message(instructions="be helpful", tools=tools)
        self.assertIsNotNone(msg)


class StatusFromFinishReasonTestCase(CustomTestCase):
    def test_only_length_maps_to_incomplete(self):
        fn = OpenAIServingResponses._status_from_finish_reason
        self.assertEqual(fn({"type": "length"}), "incomplete")
        self.assertEqual(fn("length"), "incomplete")
        for other in ({"type": "stop"}, {"type": "tool_calls"}, "stop", None):
            self.assertEqual(fn(other), "completed", other)


class BuildOutputTextLogprobsTestCase(CustomTestCase):
    def test_tokens_and_top_logprobs_are_converted(self):
        meta_info = {
            "output_token_logprobs": [(-0.1, 10, "Hello"), (-0.2, 11, " world")],
            "output_top_logprobs": [
                [(-0.1, 10, "Hello"), (-2.0, 12, "Hi")],
                [(-0.2, 11, " world"), (-3.0, 13, " earth")],
            ],
        }
        out = _build_output_text_logprobs(meta_info)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].token, "Hello")
        self.assertEqual(out[0].logprob, -0.1)
        self.assertEqual(out[0].bytes, list("Hello".encode("utf-8")))
        self.assertEqual(len(out[0].top_logprobs), 2)
        self.assertEqual(out[0].top_logprobs[0].token, "Hello")
        self.assertEqual(out[1].token, " world")

    def test_no_top_logprobs_yields_empty_lists(self):
        meta_info = {
            "output_token_logprobs": [(-0.5, 7, "hi")],
            "output_top_logprobs": None,
        }
        out = _build_output_text_logprobs(meta_info)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].top_logprobs, [])


class ChatToolChoiceConversionTestCase(CustomTestCase):
    def test_conversion(self):
        fn = OpenAIServingResponses._chat_tool_choice
        for s in ("auto", "required", "none"):
            self.assertEqual(fn(s), s)
        # Input is an effective_tool_choice() result, so the only object form
        # reaching here is a named function; degrading the rest to "auto"
        # happens there, once, so the echoed and the honored value agree.
        self.assertEqual(
            fn({"type": "function", "name": "get_weather"}),
            {"type": "function", "function": {"name": "get_weather"}},
        )


class EnginePassthroughTestCase(CustomTestCase):
    """Both flags cross hops with no type contract, and dropping either fails
    silently."""

    def _capture(self, serving, request, raw_request=None):
        # Let the real _process_messages run: it is the hop that turns
        # skip_special_tokens off, so mocking it would make that assertion vacuous.
        # chat_template_name=None routes it through the tokenizer's template
        # (mocked) instead of the conversation registry, which has no fixture entry.
        serving.default_chat_template_kwargs = {}
        serving.template_manager.chat_template_name = None
        captured = {}

        async def fake_generate(
            request_id,
            request_prompt,
            adapted_request,
            sampling_params,
            context,
            **kwargs,
        ):
            captured["adapted_request"] = adapted_request
            captured["sampling_params"] = sampling_params
            context.append_output(
                {
                    "text": "ok",
                    "meta_info": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "cached_tokens": 0,
                    },
                }
            )
            yield context

        serving._generate_with_builtin_tools = fake_generate
        asyncio.run(serving.create_responses(request, raw_request=raw_request))
        return captured

    def test_pd_routing_fields_forwarded_to_engine(self):
        serving = make_serving()
        raw_request = Mock(headers={"x-data-parallel-rank": "2"}, state=Mock())

        captured = self._capture(
            serving,
            ResponsesRequest(
                model="x",
                input="hi",
                bootstrap_host="10.0.0.1",
                bootstrap_port=8998,
                bootstrap_room=42,
                routed_dp_rank=1,
                disagg_prefill_dp_rank=0,
                store=False,
            ),
            raw_request=raw_request,
        )

        adapted_request = captured["adapted_request"]
        self.assertEqual(adapted_request.bootstrap_host, "10.0.0.1")
        self.assertEqual(adapted_request.bootstrap_port, 8998)
        self.assertEqual(adapted_request.bootstrap_room, 42)
        self.assertEqual(adapted_request.routed_dp_rank, 2)
        self.assertEqual(adapted_request.disagg_prefill_dp_rank, 0)

    def test_require_reasoning_forwarded_when_reasoning_parser_configured(self):
        serving = make_serving()
        serving.reasoning_parser = "deepseek-r1"
        serving.template_manager.reasoning_config = ReasoningToggleConfig(
            toggle_param="thinking", default_enabled=True
        )

        captured = self._capture(
            serving, ResponsesRequest(model="x", input="hi", store=False)
        )

        self.assertTrue(captured["adapted_request"].require_reasoning)

    def test_prefilled_think_template_opens_the_parser(self):
        """``force_reasoning`` is a template property, not a request one, so it
        drives the parser but never the engine flag -- as on the chat path."""
        serving = make_serving()
        serving.reasoning_parser = "deepseek-r1"
        serving.template_manager.force_reasoning = True

        with patch(
            "sglang.srt.entrypoints.openai.serving_responses.ReasoningParser"
        ) as parser_cls:
            parser_cls.return_value.parse_non_stream.return_value = (None, "hi")
            serving._make_response_output_items(
                ResponsesRequest(model="x", input="hi", store=False),
                "hi",
                tokenizer=Mock(),
                require_reasoning=False,
            )

        self.assertTrue(parser_cls.call_args.kwargs["force_reasoning"])

    def test_require_reasoning_false_without_reasoning_parser(self):
        serving = make_serving()
        serving.reasoning_parser = None

        captured = self._capture(
            serving, ResponsesRequest(model="x", input="hi", store=False)
        )

        self.assertFalse(captured["adapted_request"].require_reasoning)

    def test_skip_special_tokens_disabled_for_tool_requests(self):
        # _process_messages turns it off so tool-call markers survive detokenize;
        # create_responses must re-apply it to the engine sampling dict.
        serving = make_serving()
        serving.tool_call_parser = "qwen"

        captured = self._capture(
            serving,
            ResponsesRequest(
                model="x",
                input="weather",
                store=False,
                tools=[
                    {
                        "type": "function",
                        "name": "get_weather",
                        "parameters": {"type": "object"},
                    }
                ],
            ),
        )

        self.assertFalse(captured["sampling_params"]["skip_special_tokens"])


class CancelIdempotencyTestCase(CustomTestCase):
    def test_cancelling_a_terminal_response_returns_it_not_an_error(self):
        publish(
            ServerArgs(model_path="dummy", enable_response_store=True), role="tokenizer"
        )
        from sglang.srt.entrypoints.openai.protocol import ResponsesResponse

        for status in ("cancelled", "completed"):
            serving = make_serving()
            resp = ResponsesResponse.from_request(
                ResponsesRequest(model="x", input="hi", store=False),
                sampling_params={},
                model_name="x",
                created_time=0,
                output=[],
                status=status,
                usage=None,
            )
            serving.response_store[resp.id] = resp

            out = asyncio.run(serving.cancel_responses(resp.id))

            self.assertIs(out, resp, status)
            self.assertEqual(out.status, status)


class StreamingLogprobsRejectionTestCase(CustomTestCase):
    def test_stream_with_logprobs_include_rejected(self):
        import meteorjson

        serving = make_serving()
        request = ResponsesRequest(
            model="x",
            input="hi",
            store=False,
            stream=True,
            include=["message.output_text.logprobs"],
        )
        result = asyncio.run(serving.create_responses(request))
        self.assertEqual(result.status_code, 400)
        body = meteorjson.loads(result.body)
        self.assertIn("streaming mode", body["error"]["message"])


class PhysicalCacheHeadersTestCase(CustomTestCase):
    def setUp(self):
        reset_context()
        self.serving = make_serving()
        self.serving.use_harmony = False
        self.serving.default_chat_template_kwargs = {}
        self.serving.template_manager.chat_template_name = None
        self.serving.template_manager.jinja_template_content_format = "string"
        self.serving.tokenizer_manager.tokenizer.apply_chat_template.return_value = [
            1,
            2,
            3,
        ]
        self.serving.reasoning_parser = None
        self.serving.tool_call_parser = None

    def tearDown(self):
        reset_context()

    def test_k3_stream_cache_write_header_matches_final_usage(self):
        self.serving.chat_encoding_spec = "kimi_k3"
        self.serving._encoding_adapter = self.serving._build_chat_encoding_adapter()

        async def run(prompt_tokens, stop_excluded, expected_write):
            async def generate(*args, **kwargs):
                if stop_excluded:
                    first = engine_chunk("", completion_tokens=0, finish=True)
                    first["meta_info"]["finish_reason"]["stop_excluded"] = True
                else:
                    first = engine_chunk("a", completion_tokens=1)
                first["meta_info"].update(
                    prompt_tokens=prompt_tokens,
                    cache_usage={
                        "ttl_seconds": 300,
                        "read_tokens": 256,
                        "write_tokens": 68608,
                    },
                )
                yield first
                if not stop_excluded:
                    last = engine_chunk("answer", completion_tokens=255, finish=True)
                    last["meta_info"]["prompt_tokens"] = prompt_tokens
                    yield last

            self.serving.tokenizer_manager.generate_request = generate
            request = ResponsesRequest(
                model="x", input="hi", stream=True, store=False, cache_user_id="test"
            )
            result = await self.serving.create_responses(request)
            self.assertIsInstance(result, StreamingResponse)
            self.assertEqual(
                result.headers["Msh-Usage-Cache-Write-Tokens-5m"], str(expected_write)
            )
            events = event_payloads(await collect_stream_events(result.body_iterator))
            self.assertEqual(events[-1]["type"], "response.completed")
            usage = events[-1]["response"]["usage"]
            self.assertEqual(usage["input_tokens"], prompt_tokens - 3)
            self.assertEqual(usage["input_tokens_details"]["cached_tokens"], 256)
            self.assertEqual(
                usage["input_tokens_details"]["cache_write_tokens"], expected_write
            )

        with get_serving().override(enable_cache_accounting=True):
            for prompt_tokens, stop_excluded, expected_write in (
                (68864, False, 68605),  # The template suffix falls in a billed page.
                (68864, True, 68605),  # The first generated token was a stop.
                (68867, False, 68608),  # The suffix falls after the billed pages.
            ):
                with self.subTest(
                    prompt_tokens=prompt_tokens, stop_excluded=stop_excluded
                ):
                    asyncio.run(run(prompt_tokens, stop_excluded, expected_write))

    def test_physical_usage_preserves_models_and_is_independent_of_accounting(self):
        """HTTP metadata must not turn the internal response into serialized JSON."""
        for streaming in (False, True):
            for cached in (0, 2048):
                with self.subTest(streaming=streaming, cached=cached):

                    async def generate(*args, **kwargs):
                        chunk = engine_chunk("ok", finish=True)
                        chunk["meta_info"].update(
                            prompt_tokens=2051, cached_tokens=cached
                        )
                        yield chunk

                    self.serving.tokenizer_manager.generate_request = generate

                    async def run():
                        request = ResponsesRequest(
                            model="x", input="hi", stream=streaming, store=False
                        )
                        result = await self.serving.create_responses(request)
                        if streaming:
                            self.assertIsInstance(result, StreamingResponse)
                            self.assertEqual(
                                result.headers["X-Sgl-Cached-Tokens"], str(cached)
                            )
                            events = event_payloads(
                                await collect_stream_events(result.body_iterator)
                            )
                            self.assertEqual(events[0]["type"], "response.created")
                            self.assertEqual(events[-1]["type"], "response.completed")
                            self.assertEqual(
                                events[-1]["response"]["output"][0]["content"][0][
                                    "text"
                                ],
                                "ok",
                            )
                        else:
                            self.assertIsInstance(result, ResponsesResponse)
                            self.assertEqual(
                                result._response_headers,
                                {"X-Sgl-Cached-Tokens": str(cached)},
                            )
                            self.assertNotIn("_response_headers", result.model_dump())
                            self.assertNotIn(
                                "X-Sgl-Cached-Tokens", result.model_dump_json()
                            )
                            self.assertEqual(result.output[0].content[0].text, "ok")

                    asyncio.run(run())

    def test_cache_header_uses_prefill_measurement_only_on_decode(self):
        """Decode's cache reuse must not stand in for absent or cold Prefill data."""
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

                    async def generate(*args, **kwargs):
                        first = engine_chunk("ok", finish=not streaming)
                        first["meta_info"].update(
                            prompt_tokens=2051, cached_tokens=1920, **prefill_meta
                        )
                        yield first
                        if streaming:
                            final = engine_chunk("ok", finish=True)
                            final["meta_info"].update(
                                prompt_tokens=2051,
                                cached_tokens=2048,
                                prefill_cached_tokens=2048,
                            )
                            yield final

                    self.serving.tokenizer_manager.generate_request = generate

                    async def run():
                        result = await self.serving.create_responses(
                            ResponsesRequest(
                                model="x", input="hi", stream=streaming, store=False
                            )
                        )
                        if streaming:
                            self.assertIsInstance(result, StreamingResponse)
                            headers = dict(result.headers)
                            events = event_payloads(
                                await collect_stream_events(result.body_iterator)
                            )
                            self.assertEqual(events[-1]["type"], "response.completed")
                            self.assertEqual(dict(result.headers), headers)
                            return headers
                        self.assertIsInstance(result, ResponsesResponse)
                        return result._response_headers

                    with get_disagg().override(disaggregation_mode=mode):
                        headers = asyncio.run(run())
                    headers = {key.lower(): value for key, value in headers.items()}
                    if expected is None:
                        self.assertNotIn("x-sgl-cached-tokens", headers)
                    else:
                        self.assertEqual(headers["x-sgl-cached-tokens"], expected)

    def test_stream_waits_for_engine_before_committing_headers(self):
        """A no-accounting stream cannot send headers before physical usage exists."""

        async def run():
            entered, release = asyncio.Event(), asyncio.Event()

            async def generate(*args, **kwargs):
                entered.set()
                await release.wait()
                chunk = engine_chunk("ok", finish=True)
                chunk["meta_info"]["cached_tokens"] = 256
                yield chunk

            self.serving.tokenizer_manager.generate_request = generate
            task = asyncio.create_task(
                self.serving.create_responses(
                    ResponsesRequest(model="x", input="hi", stream=True, store=False)
                )
            )
            await entered.wait()
            self.assertFalse(task.done())
            release.set()
            result = await task
            self.assertIsInstance(result, StreamingResponse)
            self.assertEqual(result.headers["X-Sgl-Cached-Tokens"], "256")
            await collect_stream_events(result.body_iterator)

        asyncio.run(run())

    def test_early_engine_errors_are_http_errors_without_physical_headers(self):
        """An early error or empty engine cannot be mistaken for a successful SSE."""
        for empty in (False, True):
            with self.subTest(empty=empty):
                closed = []

                async def generate(*args, **kwargs):
                    try:
                        if not empty:
                            raise ValueError("invalid engine input")
                        if False:
                            yield
                    finally:
                        closed.append(True)

                self.serving.tokenizer_manager.generate_request = generate
                result = asyncio.run(
                    self.serving.create_responses(
                        ResponsesRequest(
                            model="x", input="hi", stream=True, store=False
                        )
                    )
                )
                self.assertIsInstance(result, ORJSONResponse)
                self.assertEqual(result.status_code, 500 if empty else 400)
                self.assertNotIn("X-Sgl-Cached-Tokens", result.headers)
                self.assertEqual(closed, [True])

    def test_failed_first_event_cannot_acquire_usage_from_a_later_event(self):
        """Headers describe the first engine event, even when it was a failure."""
        headers = {}

        async def generate(*args, **kwargs):
            failed = engine_chunk("", finish=True)
            failed["meta_info"].update(
                cached_tokens=256,
                prefill_cached_tokens=128,
                finish_reason={
                    "type": "abort",
                    "message": "failed",
                    "status_code": 500,
                },
            )
            yield failed
            subsequent = engine_chunk("ok", finish=True)
            subsequent["meta_info"].update(
                cached_tokens=1024, prefill_cached_tokens=512
            )
            yield subsequent

        self.serving.tokenizer_manager.generate_request = generate

        async def run():
            outputs = []
            async for context in self.serving._generate_with_builtin_tools(
                "resp_failed",
                "hi",
                Mock(),
                {},
                SimpleContext(),
                engine_usage_headers=headers,
            ):
                outputs.append(context.last_output)
            self.assertEqual(len(outputs), 2)
            self.assertEqual(headers, {})

        with get_disagg().override(disaggregation_mode="decode"):
            asyncio.run(run())


STORE_DISABLED_MESSAGE = (
    "Response store is disabled. Stateful Responses require "
    "--enable-response-store on a standalone server; response storage "
    "is unavailable in PD mode."
)
STORE_PD_MESSAGE = (
    "--enable-response-store is not supported with "
    "--disaggregation-mode=prefill or decode; response storage must "
    "remain disabled in PD mode."
)


@pytest.fixture(autouse=True)
def isolated_response_config():
    reset_context()
    yield
    reset_context()


@pytest.fixture
def response_serving():
    def build(enabled=False, mode="null", harmony=False):
        reset_context()
        publish(
            ServerArgs(
                model_path="dummy",
                enable_response_store=enabled,
                disaggregation_mode=mode,
            ),
            role="tokenizer",
        )
        serving = make_serving()
        serving.use_harmony = harmony
        serving.default_chat_template_kwargs = {}
        serving.template_manager.chat_template_name = None
        serving.template_manager.jinja_template_content_format = "string"
        serving.tokenizer_manager.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        serving.tokenizer_manager.abort_request = Mock()
        serving.reasoning_parser = None
        serving.tool_call_parser = None

        async def generate(*args, **kwargs):
            chunk = engine_chunk("ok", finish=True)
            if harmony:
                chunk["output_ids"] = get_encoding().render_conversation(
                    Conversation.from_messages(
                        [
                            Message.from_role_and_content(
                                Role.ASSISTANT, "ok"
                            ).with_channel("final")
                        ]
                    )
                )
                chunk["meta_info"]["completion_tokens"] = len(chunk["output_ids"])
            yield chunk

        serving.tokenizer_manager.generate_request = Mock(side_effect=generate)
        return serving

    return build


async def create_response_result(serving, request):
    result = await serving.create_responses(request)
    if request.stream:
        assert isinstance(result, StreamingResponse)
        payloads = event_payloads([event async for event in result.body_iterator])
        assert payloads[0]["type"] == "response.created"
        assert payloads[-1]["type"] == "response.completed"
        return ResponsesResponse.model_validate(payloads[-1]["response"])
    return result


def assert_response_error(response, param, message=STORE_DISABLED_MESSAGE, status=400):
    assert response.status_code == status
    assert meteorjson.loads(response.body) == {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": param,
            "code": status,
        }
    }


@pytest.mark.parametrize(
    "mode,enabled", [("null", False), ("null", True), ("decode", True)]
)
def test_response_store_configuration(mode, enabled):
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    argv = ["--model-path", "dummy", "--disaggregation-mode", mode]
    if enabled:
        argv.append("--enable-response-store")
    args = ServerArgs.from_cli_args(parser.parse_args(argv))
    if mode != "null":
        with pytest.raises(ValueError) as error:
            publish(args, role="tokenizer")
        assert str(error.value) == STORE_PD_MESSAGE
    else:
        publish(args, role="tokenizer")
        serving = make_serving()
        assert get_serving().enable_response_store is enabled
        assert serving.enable_response_store is enabled
        assert not serving.is_disaggregated


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_response_store_persistence_and_continuation(response_serving, stream, enabled):
    serving = response_serving(enabled=enabled, harmony=not stream)

    async def run():
        first = await create_response_result(
            serving, ResponsesRequest(model="x", input="first", stream=stream)
        )
        assert first.status == "completed"
        assert first.output[0].content[0].text == "ok"
        assert first.store is True
        assert not serving.background_tasks
        if not enabled:
            assert not serving.response_store and not serving.msg_store
            return
        assert serving.response_store[first.id].output == first.output
        history = list(serving.msg_store[first.id])
        assert len(history) == 2
        second = await create_response_result(
            serving,
            ResponsesRequest(
                model="x",
                input="next",
                previous_response_id=first.id,
                store=False,
                stream=stream,
            ),
        )
        if serving.use_harmony:
            generated_request = (
                serving.tokenizer_manager.generate_request.call_args.args[0]
            )
            prompt = get_encoding().decode(generated_request.input_ids)
        else:
            prompt = str(
                serving.tokenizer_manager.tokenizer.apply_chat_template.call_args.args[
                    0
                ]
            )
        assert all(text in prompt for text in ("first", "ok", "next"))
        assert second.status == "completed"
        assert second.output[0].content[0].text == "ok"
        assert second.store is False
        assert set(serving.response_store) == {first.id}
        assert set(serving.msg_store) == {first.id}
        assert serving.msg_store[first.id] == history

    asyncio.run(run())


@pytest.mark.parametrize(
    "enabled,fields,param,message",
    [
        (
            False,
            {"previous_response_id": ""},
            "previous_response_id",
            STORE_DISABLED_MESSAGE,
        ),
        (False, {}, "background", STORE_DISABLED_MESSAGE),
        (True, {}, "store", "background=true requires store=true."),
    ],
    ids=["empty-predecessor", "disabled-background", "background-without-store"],
)
def test_response_store_admission(response_serving, enabled, fields, param, message):
    serving = response_serving(enabled=enabled, mode="null" if enabled else "prefill")
    serving._make_request = AsyncMock(side_effect=AssertionError("prompt reached"))
    serving.response_store = Mock()
    serving.msg_store = Mock()
    request = ResponsesRequest(
        model="unknown", input="hi", background=True, stream=True, store=None, **fields
    )
    assert_response_error(
        asyncio.run(serving.create_responses(request)), param, message
    )
    serving._make_request.assert_not_called()
    serving.tokenizer_manager.generate_request.assert_not_called()
    assert not serving.response_store.mock_calls
    assert not serving.msg_store.mock_calls
    assert not serving.background_tasks


@pytest.mark.parametrize("enabled", [False, True])
def test_response_store_read_endpoints(response_serving, enabled):
    serving = response_serving(enabled=enabled)

    async def run():
        if not enabled:
            serving.response_store = Mock()
            serving.background_tasks = Mock()
            for method in (serving.retrieve_responses, serving.cancel_responses):
                assert_response_error(await method("bad"), "response_id")
            assert not serving.response_store.mock_calls
            assert not serving.background_tasks.mock_calls
        else:
            response = await create_response_result(
                serving, ResponsesRequest(model="x", input="hi")
            )
            assert await serving.retrieve_responses(response.id) is response
            for response_id, status in (("bad", 400), ("resp_missing", 404)):
                for method in (serving.retrieve_responses, serving.cancel_responses):
                    assert (await method(response_id)).status_code == status
                request = ResponsesRequest(
                    model="x", input="hi", previous_response_id=response_id
                )
                assert (await serving.create_responses(request)).status_code == status
        serving.tokenizer_manager.abort_request.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize(
    "outcome", ["success", "failure", "cancel_queued", "cancel_running"]
)
def test_background_task_lifecycle(response_serving, outcome):
    serving = response_serving(enabled=True)
    original_generate = serving.tokenizer_manager.generate_request

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def generate(*args, **kwargs):
            entered.set()
            await release.wait()
            if outcome == "failure":
                raise ValueError("generation failed")
            async for chunk in original_generate(*args, **kwargs):
                yield chunk

        serving.tokenizer_manager.generate_request = generate
        request = ResponsesRequest(model="x", input="hi", background=True)
        queued = await serving.create_responses(request)
        assert queued.status == "queued"
        assert queued._response_headers == {}
        assert serving.response_store[queued.id] is queued
        assert request.request_id in serving.msg_store
        task = serving.background_tasks[queued.id]
        if outcome != "cancel_queued":
            await entered.wait()
            assert (await serving.retrieve_responses(queued.id)).status == "in_progress"
        if outcome.startswith("cancel"):
            cancelled = await serving.cancel_responses(queued.id)
            assert cancelled.status == "cancelled"
            serving.tokenizer_manager.abort_request.assert_called_once_with(
                rid=queued.id
            )
            assert task.done()
            if outcome == "cancel_queued":
                assert task.cancelled()
        else:
            release.set()
            await task
            assert serving.response_store[queued.id].status == (
                "failed" if outcome == "failure" else "completed"
            )
        assert not serving.background_tasks

    asyncio.run(run())


def test_active_stream_cancel_and_final_history(response_serving):
    serving = response_serving(enabled=True, harmony=True)

    async def run():
        request = ResponsesRequest(model="x", input="hi", background=True, stream=True)
        stream = await serving.create_responses(request)
        assert isinstance(stream, StreamingResponse)
        assert "response.created" in await anext(stream.body_iterator)
        assert not serving.background_tasks
        assert (await serving.cancel_responses(request.request_id)).status_code == 404
        serving.tokenizer_manager.abort_request.assert_not_called()
        events = [event async for event in stream.body_iterator]
        assert event_payloads(events)[-1]["type"] == "response.completed"
        assert serving.response_store[request.request_id].status == "completed"
        assert len(serving.msg_store[request.request_id]) == 2

    asyncio.run(run())


INLINE_SYSTEM_TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}{% endfor %}"
)


@pytest.mark.parametrize(
    "encoding_spec, chat_template_name, jinja_template, preserve",
    [
        ("kimi_k3", None, None, True),
        ("dsv32", None, INLINE_SYSTEM_TEMPLATE, False),
        (None, None, INLINE_SYSTEM_TEMPLATE, True),
        (None, "llama-3", INLINE_SYSTEM_TEMPLATE, False),
        (None, None, "{{ messages[0]['content'] }}", False),
    ],
)
def test_inline_instruction_keeps_history_prefix(
    encoding_spec, chat_template_name, jinja_template, preserve
):
    """An appended developer instruction stays in place when the renderer supports
    inline system; hoisting it rewrites the prompt prefix and defeats KV reuse."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tokenizer_manager = MockTokenizerManager()
    tokenizer_manager.tokenizer.chat_template = jinja_template
    template_manager = MockTemplateManager()
    template_manager.chat_template_name = chat_template_name
    with (
        patch.object(
            OpenAIServingResponses,
            "_resolve_chat_encoding_spec",
            return_value=encoding_spec,
        ),
        patch("sglang.srt.entrypoints.openai.serving_chat.check_walle_installed"),
    ):
        serving = OpenAIServingResponses(tokenizer_manager, template_manager)
    history = [
        {"role": "user", "content": "Existing conversation"},
        {"role": "assistant", "content": "Previous answer"},
    ]
    appended = [
        {"role": "developer", "content": "New instruction"},
        {"role": "user", "content": "Next turn"},
    ]
    before = serving._construct_input_messages(
        ResponsesRequest(model="x", instructions="Stable instructions", input=history)
    )
    after = serving._construct_input_messages(
        ResponsesRequest(
            model="x", instructions="Stable instructions", input=history + appended
        )
    )
    if preserve:
        assert after[: len(before)] == before
        assert after[len(before)]["role"] == "system"
        assert "New instruction" in after[len(before)]["content"]
    else:
        assert [m["role"] for m in after].count("system") == 1
        assert "New instruction" in after[0]["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_completion_preserves_cancelled_response(response_serving, stream):
    serving = response_serving(enabled=True, harmony=not stream)
    request = ResponsesRequest(model="x", input="hi", stream=stream)
    cancelled = ResponsesResponse.from_request(
        request,
        {},
        model_name="x",
        created_time=0,
        output=[],
        status="cancelled",
        usage=None,
    )
    serving.response_store[request.request_id] = cancelled
    serving.msg_store[request.request_id] = ["original"]
    if stream:
        StreamFixture(serving, request).run([engine_chunk("ok", finish=True)])
    else:
        messages = serving._construct_input_messages_with_harmony(request, None)
        context = HarmonyContext(messages, {})

        async def generate():
            async for chunk in serving.tokenizer_manager.generate_request():
                context.append_output(chunk)
                yield context

        response = asyncio.run(
            serving.responses_full_generator(
                request,
                {},
                generate(),
                context,
                "x",
                Mock(),
                RequestResponseMetadata(request_id=request.request_id),
                require_reasoning=False,
            )
        )
        assert response.status == "completed"
    assert serving.response_store[request.request_id] is cancelled
    assert serving.msg_store[request.request_id] == ["original"]


def test_pd_builtin_tool_admission(response_serving):
    serving = response_serving(mode="prefill", harmony=True)
    serving.tool_server = Mock()
    serving.supports_browsing = True
    request = ResponsesRequest(model="x", input="hi", tools=[{"type": "web_search"}])
    result = asyncio.run(serving.create_responses(request))
    assert result.status_code == 400
    assert meteorjson.loads(result.body)["error"]["param"] == "tools"
    serving.tool_server.get_tool_session.assert_not_called()
    serving.tokenizer_manager.generate_request.assert_not_called()


def test_standalone_builtin_tools_without_storage(response_serving):
    serving = response_serving(harmony=True)
    tool_session = Mock()
    tool_session.call_tool = AsyncMock(
        return_value=Mock(content=[Mock(text="Search result: 42")])
    )

    @asynccontextmanager
    async def session(name):
        yield tool_session

    turns = iter(
        [
            Message.from_role_and_content(Role.ASSISTANT, '{"query":"answer"}')
            .with_channel("commentary")
            .with_recipient("browser.search"),
            Message.from_role_and_content(
                Role.ASSISTANT, "The answer is 42."
            ).with_channel("final"),
        ]
    )

    async def generate(*args, **kwargs):
        chunk = engine_chunk("", finish=True)
        chunk["meta_info"]["cached_tokens"] = (
            256 if serving.tokenizer_manager.generate_request.call_count == 1 else 1024
        )
        chunk["output_ids"] = get_encoding().render_conversation(
            Conversation.from_messages([next(turns)])
        )
        if serving.tokenizer_manager.generate_request.call_count == 1:
            # The parser starts inside the prompt's open assistant header.
            chunk["output_ids"] = chunk["output_ids"][2:]
        chunk["meta_info"]["completion_tokens"] = len(chunk["output_ids"])
        yield chunk

    serving.tokenizer_manager.generate_request = Mock(side_effect=generate)
    serving.tool_server = Mock()
    serving.tool_server.get_tool_session = session
    serving.tool_server.get_tool_description.return_value = ToolNamespaceConfig(
        name="browser", description="Browser", tools=[]
    )
    serving.supports_browsing = True
    request = ResponsesRequest(model="x", input="hi", tools=[{"type": "web_search"}])
    response = asyncio.run(create_response_result(serving, request))
    assert isinstance(response, ResponsesResponse), response.body
    tool_session.call_tool.assert_awaited_once_with("search", {"query": "answer"})
    assert response.status == "completed"
    assert response.output[-1].content[0].text == "The answer is 42."
    assert response._response_headers == {"X-Sgl-Cached-Tokens": "256"}
    assert serving.tokenizer_manager.generate_request.call_count == 2
    continuation = serving.tokenizer_manager.generate_request.call_args_list[1].args[0]
    assert "Search result: 42" in get_encoding().decode(continuation.input_ids)
    assert not serving.msg_store and not serving.response_store


def test_pd_tool_continuation_stops_before_side_effect(response_serving):
    serving = response_serving(mode="decode")
    context = Mock()
    context.need_builtin_tool_call.return_value = True
    context.call_tool = AsyncMock()

    async def run():
        async for _ in serving._generate_with_builtin_tools(
            "resp_tool", "hi", Mock(), {}, context
        ):
            pass

    with pytest.raises(ValueError, match="disaggregation"):
        asyncio.run(run())
    context.call_tool.assert_not_awaited()
    assert serving.tokenizer_manager.generate_request.call_count == 1


def _harmony_turn_ids(message):
    # The parser starts inside the prompt's open assistant header.
    return get_encoding().render_conversation(Conversation.from_messages([message]))[2:]


def _harmony_turn_chunks(output_ids, *, stream, prompt_tokens=5, cached_tokens=0):
    # A stream delivers cumulative output_ids; a full response delivers one chunk.
    sizes = range(1, len(output_ids) + 1) if stream else [len(output_ids)]
    for size in sizes:
        chunk = engine_chunk(None, size, finish=size == len(output_ids))
        chunk["output_ids"] = output_ids[:size]
        chunk["meta_info"].update(
            prompt_tokens=prompt_tokens, cached_tokens=cached_tokens
        )
        yield chunk


def test_streaming_harmony_context_continues_after_tool_output():
    """A streamed turn that follows a builtin tool result is parsed from its
    first token, and usage sums the output tokens of both turns."""
    call_ids = _harmony_turn_ids(
        Message.from_role_and_content(Role.ASSISTANT, "print(1)")
        .with_channel("commentary")
        .with_recipient("python")
    )
    final_ids = _harmony_turn_ids(
        Message.from_role_and_content(Role.ASSISTANT, "ok").with_channel("final")
    )
    tool_output = Message.from_author_and_content(
        Author.new(Role.TOOL, "python"), "1"
    ).with_recipient("assistant")

    context = StreamingHarmonyContext([], {})
    for chunk in _harmony_turn_chunks(call_ids, stream=True):
        context.append_output(chunk)
    context.append_output([tool_output])
    context.render_for_completion()
    for chunk in _harmony_turn_chunks(final_ids, stream=True):
        context.append_output(chunk)

    final = context.messages[-1]
    assert final.channel == "final"
    assert final.content[0].text == "ok"
    assert context.num_output_tokens == len(call_ids) + len(final_ids)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
