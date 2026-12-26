"""Kimi K3 tool and response JSON schema verdicts and grammar at the serving entry points.

Full deployment acceptance uses tests/tool_call_json_schema in
MoonshotAI/Kimi-Vendor-Verifier at 7b938c38bbd89c2404a9ed5e7cb40da8079206b4.
"""

import json
import os
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

from utils import collect_stream_events, engine_chunk, event_payloads, make_serving
from xgrammar import GrammarCompiler, GrammarMatcher, TokenizerInfo

from sglang.srt.entrypoints.anthropic.protocol import (
    AnthropicCountTokensRequest,
    AnthropicMessagesRequest,
)
from sglang.srt.entrypoints.anthropic.serving import AnthropicServing
from sglang.srt.entrypoints.openai import serving_chat
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    Function,
    ResponsesRequest,
    TokenizeRequest,
    TokenizeResponse,
    Tool,
)
from sglang.srt.entrypoints.openai.serving_responses import OpenAIServingResponses
from sglang.srt.entrypoints.openai.serving_tokenize import OpenAIServingTokenize
from sglang.srt.environ import ToolStrictLevel, envs
from sglang.srt.function_call import kimi_k3_tool_schema
from sglang.srt.function_call.kimi_k3_tool_schema import (
    KimiK3ToolSchemaInternalError,
    WalleBusyError,
    WalleCrashError,
    WalleReply,
    WalleTimeoutError,
    WalleWorkerPool,
    _WalleSchemaResolver,
    _WalleVerdictCache,
)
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
from sglang.srt.runtime_context import reset_context
from sglang.srt.sampling.sampling_params import get_request_reasoning_in_grammar
from sglang.srt.observability import request_logger
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kimi_k3_tool_schema_utils import (
    run_on_tool_schema_loop,
    walle_installed,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# The required self-reference has no finite instance.
_REJECTED = {
    "type": "object",
    "properties": {"n": {"$ref": "#/$defs/N"}},
    "required": ["n"],
    "$defs": {
        "N": {
            "type": "object",
            "properties": {"n": {"$ref": "#/$defs/N"}},
            "required": ["n"],
        }
    },
}
# Walle drops the undeclared required name so the grammar can compile.
# Non-string values keep a raw-text argument from absorbing its successor.
_SERVED = {
    "type": "object",
    "properties": {"b": {"type": "integer"}, "a": {"type": "boolean"}},
    "required": ["a", "undeclared"],
}
_REJECTION = (
    "Invalid request: tools.function.parameters is not a valid moonshot "
    "flavored json schema, details: <"
)


def _object_schema():
    return {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a", "undeclared"],
    }


def _tool(parameters, *, name="f", strict=True):
    return Tool(function=Function(name=name, parameters=parameters, strict=strict))


def _argument(key, kind, value):
    return f'<|open|>argument key="{key}" type="{kind}"<|sep|>{value}{ARGUMENT_CLOSE}'


def _call(*arguments, tool="f"):
    return (
        f'{TOOLS_OPEN}<|open|>call tool="{tool}" index="1"<|sep|>'
        + "".join(arguments)
        + CALL_CLOSE
        + TOOLS_CLOSE
    )


_DECLARED_ORDER = _call(
    _argument("b", "number", "1"), _argument("a", "boolean", "true")
)
_SORTED_ORDER = _call(_argument("a", "boolean", "true"), _argument("b", "number", "1"))

# Bytes plus <|close|> as one special token, as K3 emits it.
_CLOSE_TOKEN = "<|close|>"
_COMPILER = GrammarCompiler(
    TokenizerInfo([bytes([i]) for i in range(256)] + [_CLOSE_TOKEN.encode()])
)


def _token_accepts(compiled, text):
    token_ids, start = [], 0
    while (index := text.find(_CLOSE_TOKEN, start)) != -1:
        token_ids.extend(text[start:index].encode())
        token_ids.append(256)
        start = index + len(_CLOSE_TOKEN)
    token_ids.extend(text[start:].encode())
    matcher = GrammarMatcher(compiled)
    return all(matcher.accept_token(t) for t in token_ids) and matcher.is_completed()


_run = run_on_tool_schema_loop


class _ToolSchemaServingTest(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        self.serving = make_serving(tool_call_parser="kimi_k3")
        self.serving.default_chat_template_kwargs = {}
        self.serving.template_manager.chat_template_name = None
        manager = self.serving.tokenizer_manager
        manager.tokenizer.apply_chat_template.return_value = [1, 2]
        manager.process_request_preprocessor = None
        manager.request_logger = Mock(log_requests=False, log_requests_level=0)

        async def run_in_request_preprocessor(func, *args, **kwargs):
            return func(*args, **kwargs)

        manager.run_in_request_preprocessor = run_in_request_preprocessor
        self.internal_request = None

        async def generate(internal_request, raw_request=None):
            self.internal_request = internal_request
            chunk = engine_chunk("ok", finish=True)
            chunk["meta_info"]["weight_version"] = "default"
            yield chunk

        manager.generate_request = generate

    def _mock_worker_pool(self):
        pool = Mock(spec=WalleWorkerPool)

        async def make_resolver():
            return _WalleSchemaResolver(pool=pool, cache=_WalleVerdictCache(1 << 20))

        patcher = patch.object(
            kimi_k3_tool_schema,
            "_process_walle_resolver",
            return_value=_run(make_resolver()),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        return pool

    def _assert_grammar(self, *, accepts=(_DECLARED_ORDER,), rejects=(_SORTED_ORDER,)):
        compiled = _COMPILER.compile_structural_tag(
            self.internal_request.sampling_params["structural_tag"]
        )
        # With thinking off the prompt leaves the response channel open.
        prefixes = ("", RESPONSE_CLOSE)
        for call in accepts:
            self.assertTrue(
                any(_token_accepts(compiled, p + call) for p in prefixes), call
            )
        for call in rejects:
            self.assertFalse(
                any(_token_accepts(compiled, p + call) for p in prefixes), call
            )

    # Also the gRPC bridge's path.
    def _chat(self, *tools, raw_request=None, **fields):
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Call f."}],
            tools=list(tools),
            tool_choice="required",
            **fields,
        )
        raw_request = raw_request or Mock(headers={})
        return _run(self.serving.handle_request(request, raw_request))

    def _responses(self, parameters, raw_request=None, **fields):
        request = ResponsesRequest(
            model="x",
            input="Call f.",
            store=False,
            tools=[
                {
                    "type": "function",
                    "name": "f",
                    "parameters": parameters,
                    "strict": True,
                }
            ],
            tool_choice="required",
            **fields,
        )
        return _run(self.serving.create_responses(request, raw_request))

    def _anthropic_body(self, parameters, **fields):
        return {
            "model": "x",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Call f."}],
            "tools": [{"name": "f", "input_schema": parameters, "strict": True}],
            "tool_choice": {"type": "any"},
            **fields,
        }

    def _tokenize(
        self, parameters=None, *, response_format=None, strict=True, **fields
    ):
        tokenize = OpenAIServingTokenize(self.serving.tokenizer_manager)
        tokenize.chat_serving = self.serving
        self.serving.tokenizer_manager.tokenizer.model_max_length = 4096
        body = {
            "model": "x",
            "messages": [{"role": "user", "content": "Call f."}],
            **fields,
        }
        if parameters is not None:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "parameters": parameters,
                        "strict": strict,
                    },
                }
            ]
        if response_format is not None:
            body["response_format"] = response_format
        request = TokenizeRequest.model_validate(body)
        return _run(tokenize._handle_non_streaming_request(request, request, None))

    def _chat_response_format(self, schema, *, strict=True, raw_request=None, **fields):
        js = {"name": "answer", "schema": schema}
        if strict is not None:
            js["strict"] = strict
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Return JSON."}],
            response_format={"type": "json_schema", "json_schema": js},
            **fields,
        )
        raw_request = raw_request or Mock(headers={})
        return _run(self.serving.handle_request(request, raw_request))

    def _responses_text_format(
        self, schema, *, strict=True, raw_request=None, **fields
    ):
        fmt = {
            "type": "json_schema",
            "name": "answer",
            "description": "Structured answer",
            "schema": schema,
        }
        if strict is not None:
            fmt["strict"] = strict
        request = ResponsesRequest(
            model="x",
            input="Return JSON.",
            store=False,
            text={"format": fmt},
            **fields,
        )
        return _run(self.serving.create_responses(request, raw_request))

    def _anthropic_output_config(
        self, schema, *, stream=False, raw_request=None, **fields
    ):
        anthropic = AnthropicServing(self.serving)
        request = AnthropicMessagesRequest.model_validate(
            {
                "model": "x",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Return JSON."}],
                "output_config": {"format": {"type": "json_schema", "schema": schema}},
                "stream": stream,
                **fields,
            }
        )
        raw_request = raw_request or Mock(headers={})
        return _run(anthropic.handle_messages(request, raw_request))


@unittest.skipUnless(walle_installed(), "walle is not installed")
class TestKimiK3ToolSchemaEntryPoints(_ToolSchemaServingTest):
    def test_non_strict_boolean_tool_parameters_are_rejected_by_walle(self):
        """Boolean schemas pass the metaschema check and still need Walle's verdict."""
        for parameters in (False, True):
            with self.subTest(parameters=parameters):
                response = self._chat(_tool(parameters, strict=False))
                self.assertIsNone(self.internal_request)
                self.assertEqual(response.status_code, 400)
                message = json.loads(response.body)["error"]["message"]
                self.assertIn(_REJECTION, message)
                self.assertIn("got bool", message)

    def test_chat(self):
        response = self._chat(_tool(_REJECTED))
        self.assertEqual(response.status_code, 400)
        self.assertIn(_REJECTION, response.body.decode())
        self.assertIsNone(self.internal_request)

        self._chat(_tool(_SERVED))
        self._assert_grammar()

    def test_responses(self):
        response = self._responses(_REJECTED)
        self.assertEqual(response.status_code, 400)
        self.assertIn(_REJECTION, response.body.decode())
        self.assertIsNone(self.internal_request)

        self._responses(_SERVED)
        self._assert_grammar()

    def test_nullable_containers_in_json_answers(self):
        schema = {
            "type": "object",
            "properties": {
                "record": {
                    "type": ["object", "null"],
                    "properties": {
                        "values": {
                            "type": ["null", "array"],
                            "items": {"type": ["string", "null"]},
                        }
                    },
                    "required": ["values"],
                    "additionalProperties": False,
                }
            },
            "required": ["record"],
            "additionalProperties": False,
        }
        for call in (
            self._responses_text_format,
            self._chat_response_format,
            self._anthropic_output_config,
        ):
            for level in ("lite", "loose"):
                with self.subTest(route=call.__name__, level=level):
                    self.internal_request = None
                    call(schema, schema_validation_level=level)
                    self.assertIsNotNone(self.internal_request)
                    self._assert_grammar(
                        accepts=(
                            '{"record":null}' + RESPONSE_CLOSE,
                            '{"record":{"values":null}}' + RESPONSE_CLOSE,
                            '{"record":{"values":["a",null]}}' + RESPONSE_CLOSE,
                        ),
                        rejects=(
                            '{"record":"wrong"}' + RESPONSE_CLOSE,
                            '{"record":{}}' + RESPONSE_CLOSE,
                            '{"record":{"values":null,"extra":0}}' + RESPONSE_CLOSE,
                            '{"record":{"values":"wrong"}}' + RESPONSE_CLOSE,
                            '{"record":{"values":[1]}}' + RESPONSE_CLOSE,
                        ),
                    )
            for level in ("strict", "ultra"):
                with self.subTest(route=call.__name__, level=level):
                    self.internal_request = None
                    response = call(schema, schema_validation_level=level)
                    self.assertEqual(response.status_code, 400)
                    self.assertIn("multiple types", response.body.decode())
                    self.assertIsNone(self.internal_request)

    def test_nullable_numeric_enum_in_answers(self):
        for call, kind, null_first, nullable in product(
            (self._chat_response_format, self._responses_text_format),
            ("integer", "number"),
            (False, True),
            (False, True),
        ):
            types = ["null", kind] if null_first else [kind, "null"]
            values = [1, 2] if kind == "integer" else [1.5, 2]
            enum = values + [None] if nullable else values
            schema = {
                "type": "object",
                "properties": {
                    "v": {
                        "type": ["array", "null"],
                        "items": {"type": types, "enum": enum},
                    }
                },
                "required": ["v"],
            }
            with self.subTest(route=call.__name__, types=types, enum=enum):
                self.internal_request = None
                call(schema)
                self.assertIsNotNone(self.internal_request)
                good = ['{"v":null}', '{"v":[2]}']
                bad = ['{"v":[9]}', '{"v":["x"]}']
                (good if nullable else bad).append('{"v":[null]}')
                self._assert_grammar(
                    accepts=[x + RESPONSE_CLOSE for x in good],
                    rejects=[x + RESPONSE_CLOSE for x in bad],
                )
                kwargs = self.serving.tokenizer_manager.tokenizer.apply_chat_template.call_args.kwargs
                self.assertEqual(
                    kwargs["response_format"]["json_schema"]["schema"],
                    schema,
                )

    def test_nullable_scalar_constraints_survive_canonicalization(self):
        fields = {
            "active": {"type": ["boolean", "null"], "default": None},
            "score": {"type": ["null", "integer"], "minimum": 0},
            "tags": {
                "type": ["array", "null"],
                "uniqueItems": False,
                "items": {"type": ["string", "null"], "minLength": 1, "default": None},
            },
        }
        schema = {
            "type": ["object", "null"],
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
            "minProperties": 1,
            "maxProperties": 3,
        }
        valid = {"active": True, "score": 0, "tags": ["ok", None]}
        invalid = (
            {"active": 1},
            {"score": -1},
            {"tags": [""]},
            {"tags": [1]},
            {"tags": "x"},
            {"other": 1},
        )
        for level in ("lite", "loose"):
            with self.subTest(level=level):
                self.internal_request = None
                self._responses_text_format(schema, schema_validation_level=level)
                self.assertIsNotNone(self.internal_request)
                self._assert_grammar(
                    accepts=(
                        "null" + RESPONSE_CLOSE,
                        json.dumps(valid) + RESPONSE_CLOSE,
                        json.dumps(dict.fromkeys(fields)) + RESPONSE_CLOSE,
                    ),
                    rejects=["{}" + RESPONSE_CLOSE]
                    + [
                        json.dumps({**valid, **bad}) + RESPONSE_CLOSE for bad in invalid
                    ],
                )

    def test_nullable_record_metadata_stays_out_of_the_grammar(self):
        for metadata in (
            {"$id": "record"},
            {"$schema": "https://json-schema.org/draft/2020-12/schema"},
            {"x-display": "record"},
            {"nullable": True},
        ):
            with self.subTest(metadata=metadata):
                record = {
                    **metadata,
                    "type": ["object", "null"],
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                }
                schema = {
                    "type": "object",
                    "properties": {"v": record},
                    "required": ["v"],
                }
                self.internal_request = None
                self._responses_text_format(schema)
                self.assertIsNotNone(self.internal_request)
                self._assert_grammar(
                    accepts=(
                        '{"v":null}' + RESPONSE_CLOSE,
                        '{"v":{"n":1}}' + RESPONSE_CLOSE,
                    ),
                    rejects=(
                        '{"v":"bad"}' + RESPONSE_CLOSE,
                        '{"v":{}}' + RESPONSE_CLOSE,
                    ),
                )

    def test_nullable_patterns_preserve_compatible_length_bounds(self):
        cases = (
            ({"minLength": 2}, "^[A-Z]+$", "AB", ("A", "ab")),
            ({"maxLength": 2}, "^[A-Z]+$", "AB", ("ABC", "ab")),
            (
                {"minLength": 6, "maxLength": 7},
                "^ABC-[0-9]+$",
                "ABC-12",
                ("ABC-1", "ABC-1234", "abc-12"),
            ),
            ({"minLength": 3}, "^(ab|c)+$", "abc", ("xyz",)),
        )
        for (bounds, pattern, good, bad), types, call in product(
            cases,
            (["string", "null"], ["null", "string"]),
            (
                self._responses_text_format,
                self._chat_response_format,
                self._anthropic_output_config,
            ),
        ):
            with self.subTest(
                route=call.__name__, pattern=pattern, bounds=bounds, types=types
            ):
                schema = {
                    "type": "object",
                    "properties": {"v": {"type": types, "pattern": pattern, **bounds}},
                    "required": ["v"],
                }
                self.internal_request = None
                call(schema)
                self.assertIsNotNone(self.internal_request)
                template = self.serving.tokenizer_manager.tokenizer.apply_chat_template
                self.assertEqual(
                    template.call_args.kwargs["response_format"]["json_schema"][
                        "schema"
                    ],
                    schema,
                )
                self._assert_grammar(
                    accepts=[
                        json.dumps({"v": v}) + RESPONSE_CLOSE for v in (None, good)
                    ],
                    rejects=[json.dumps({"v": v}) + RESPONSE_CLOSE for v in (1, *bad)],
                )

    def test_nullable_string_invalid_length_is_a_request_error(self):
        for level, bounds in product(
            ("lite", "loose"),
            (
                {"minLength": "2"},
                {"minLength": 2**32, "maxLength": "2"},
                {"minLength": 2**32, "maxLength": -1},
            ),
        ):
            with self.subTest(level=level, bounds=bounds):
                self.internal_request = None
                response = self._responses_text_format(
                    {"type": ["string", "null"], "pattern": "^[A-Z]+$", **bounds},
                    schema_validation_level=level,
                )
                self.assertIsNone(self.internal_request)
                self.assertEqual(response.status_code, 400)

    def test_nullable_pattern_with_contradictory_bounds_only_accepts_null(self):
        for pattern, minimum in (("^(AB|XY)$", 3), ("^[A-Z]+$", 2**32)):
            with self.subTest(pattern=pattern, minimum=minimum):
                field = {
                    "type": ["string", "null"],
                    "pattern": pattern,
                    "minLength": minimum,
                    "maxLength": 2,
                }
                self.internal_request = None
                self._responses_text_format(
                    {"type": "object", "properties": {"v": field}, "required": ["v"]}
                )
                self.assertIsNotNone(self.internal_request)
                self._assert_grammar(
                    accepts=('{"v":null}' + RESPONSE_CLOSE,),
                    rejects=('{"v":"AB"}' + RESPONSE_CLOSE,),
                )

    def test_non_nullable_string_rejects_incompatible_constraints(self):
        response = self._responses_text_format(
            {"type": "string", "pattern": "^[A-Z]+$", "minLength": 2}
        )
        self.assertIsNone(self.internal_request)
        self.assertEqual(response.status_code, 400)
        self.assertIn("cannot be enforced together", response.body.decode())

    def test_nullable_object_requires_dynamic_keys(self):
        for policy, call in product(
            (
                {},
                {"additionalProperties": True},
                {"additionalProperties": {"type": "integer"}},
                {"additionalProperties": False},
            ),
            (
                self._responses_text_format,
                self._chat_response_format,
                self._anthropic_output_config,
            ),
        ):
            with self.subTest(route=call.__name__, policy=policy):
                field = {
                    "type": ["object", "null"],
                    "properties": {},
                    "required": ["n"],
                    **policy,
                }
                schema = {
                    "type": "object",
                    "properties": {"v": field},
                    "required": ["v"],
                }
                self.internal_request = None
                call(schema)
                self.assertIsNotNone(self.internal_request)
                valid, invalid = [None], [{}, {"m": 1}, 1]
                if policy.get("additionalProperties") is False:
                    invalid.append({"n": 1})
                else:
                    valid.extend([{"n": 1}, {"n": 1, "m": 2}])
                    if isinstance(policy.get("additionalProperties"), dict):
                        invalid.extend([{"n": "x"}, {"n": 1, "m": "x"}])
                    else:
                        valid.append({"n": "x", "m": []})
                self._assert_grammar(
                    accepts=[json.dumps({"v": v}) + RESPONSE_CLOSE for v in valid],
                    rejects=[json.dumps({"v": v}) + RESPONSE_CLOSE for v in invalid],
                )

    def test_nullable_containers_preserve_item_and_property_policies(self):
        empty_object = {"type": ["object", "null"], "properties": {}}
        cases = (
            (empty_object, ({}, {"n": 1}, {"key": "x"}), ([],)),
            ({**empty_object, "additionalProperties": True}, ({"n": [0]},), (1,)),
            ({**empty_object, "additionalProperties": False}, ({},), ({"n": 1},)),
            (
                {**empty_object, "additionalProperties": {"type": "string"}},
                ({"key": "x"},),
                ({"n": 1},),
            ),
            ({"type": ["array", "null"], "minItems": 1}, ([1], ["x"]), ([],)),
            ({"type": ["null", "array"], "maxItems": 2}, ([], [1, "x"]), ([1, 2, 3],)),
            (
                {
                    "type": ["array", "null"],
                    "minItems": 1,
                    "items": {"type": "integer"},
                },
                ([1],),
                ([], ["x"]),
            ),
        )
        for (field, valid, invalid), call in product(
            cases,
            (
                self._responses_text_format,
                self._chat_response_format,
                self._anthropic_output_config,
            ),
        ):
            with self.subTest(route=call.__name__, field=field):
                schema = {
                    "type": "object",
                    "properties": {"v": field},
                    "required": ["v"],
                }
                self.internal_request = None
                call(schema)
                self.assertIsNotNone(self.internal_request)
                self._assert_grammar(
                    accepts=[
                        json.dumps({"v": value}) + RESPONSE_CLOSE
                        for value in (None, *valid)
                    ],
                    rejects=[
                        json.dumps({"v": value}) + RESPONSE_CLOSE
                        for value in ("x", *invalid)
                    ],
                )

    def test_nullable_containers_keep_shape_with_unsupported_keywords(self):
        cases = (
            (
                {
                    "type": ["array", "null"],
                    "items": {"type": "string"},
                    "uniqueItems": True,
                },
                ["a", "b"],
                [1],
            ),
            (
                {"type": ["object", "null"], "properties": {}, "minProperties": 1},
                {"x": 1},
                [],
            ),
            (
                {"type": ["null", "object"], "properties": {}, "maxProperties": 0},
                {},
                {"x": 1},
            ),
            (
                {
                    "type": ["null", "object"],
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                    "maxProperties": 1,
                },
                {"n": 1},
                {},
            ),
        )
        for (field, valid, invalid), (call, kwargs) in product(
            cases,
            (
                (self._responses_text_format, {}),
                (self._responses_text_format, {"strict": False}),
                (self._chat_response_format, {}),
                (self._chat_response_format, {"strict": None}),
                (self._chat_response_format, {"strict": False}),
                (self._anthropic_output_config, {}),
            ),
        ):
            with self.subTest(route=call.__name__, field=field, **kwargs):
                schema = {
                    "type": "object",
                    "properties": {"v": field},
                    "required": ["v"],
                }
                self.internal_request = None
                call(schema, **kwargs)
                self.assertIsNotNone(self.internal_request)
                if call == self._chat_response_format and kwargs.get("strict") is False:
                    self.assertIsNone(
                        self.internal_request.sampling_params.get("structural_tag")
                    )
                    continue
                self._assert_grammar(
                    accepts=(
                        '{"v":null}' + RESPONSE_CLOSE,
                        json.dumps({"v": valid}) + RESPONSE_CLOSE,
                    ),
                    rejects=(
                        '{"v":"x"}' + RESPONSE_CLOSE,
                        json.dumps({"v": invalid}) + RESPONSE_CLOSE,
                    ),
                )
                template = self.serving.tokenizer_manager.tokenizer.apply_chat_template
                self.assertEqual(
                    template.call_args.kwargs["response_format"]["json_schema"][
                        "schema"
                    ],
                    schema,
                )

    def test_answer_schema_expansion_at_the_walle_size_limit(self):
        # The nullable array adds 19 bytes. Walle measures compact JSON.
        schema = {
            "type": "object",
            "properties": {
                "v": {"type": ["array", "null"], "items": {"type": "integer"}}
            },
            "required": ["v"],
            "additionalProperties": False,
            "description": "",
        }
        size = len(json.dumps(schema, separators=(",", ":")))
        for original_size in (119980, 119981, 119982):
            schema["description"] = "x" * (original_size - size)
            with self.subTest(original_size=original_size):
                self.internal_request = None
                self._responses_text_format(schema)
                self.assertIsNotNone(self.internal_request)
                self._assert_grammar(
                    accepts=(
                        '{"v":null}' + RESPONSE_CLOSE,
                        '{"v":[1]}' + RESPONSE_CLOSE,
                    ),
                    rejects=("{}" + RESPONSE_CLOSE, '{"v":["x"]}' + RESPONSE_CLOSE),
                )
                kwargs = self.serving.tokenizer_manager.tokenizer.apply_chat_template.call_args.kwargs
                self.assertEqual(
                    kwargs["response_format"]["json_schema"]["schema"], schema
                )

    def test_expansion_over_size_limit_preserves_both_fields(self):
        # No annotations to strip. Reverting to the original would erase v.
        values = ["a" * 60000, "", "ok"]
        numbers = [1, 10**16, 2 * 10**16, 3 * 10**16, 4 * 10**16]
        schema = {
            "type": "object",
            "properties": {
                "v": {
                    "type": ["array", "null"],
                    "items": {"type": "number", "enum": numbers},
                },
                "s": {"type": "string", "enum": values},
            },
            "required": ["v", "s"],
        }
        # Go marshals each of these characters as a six-byte escape.
        escaped = "<>&\u2028\u2029" * 4
        remaining = 119990 - len(json.dumps(schema, separators=(",", ":")))
        values[1] = escaped + "b" * (remaining - 6 * len(escaped))
        # Python uses exponents here. Go still counts the full decimal digits.
        numbers[1:] = [float(n) for n in numbers[1:]]
        for call, strict in (
            (self._chat_response_format, True),
            (self._responses_text_format, True),
            (self._responses_text_format, False),
        ):
            for stream in (False, True):
                with self.subTest(route=call.__name__, strict=strict, stream=stream):
                    self.internal_request = None
                    call(schema, strict=strict, stream=stream)
                    self.assertIsNotNone(self.internal_request)
                    self._assert_grammar(
                        accepts=(
                            '{"v":null,"s":"ok"}' + RESPONSE_CLOSE,
                            '{"v":[1],"s":"ok"}' + RESPONSE_CLOSE,
                        ),
                        rejects=(
                            '{"v":"x","s":"ok"}' + RESPONSE_CLOSE,
                            '{"v":[2],"s":"ok"}' + RESPONSE_CLOSE,
                            '{"v":["x"],"s":"ok"}' + RESPONSE_CLOSE,
                            '{"v":null,"s":"wrong"}' + RESPONSE_CLOSE,
                        ),
                    )
        self._chat_response_format(schema, strict=False)
        self.assertIsNone(self.internal_request.sampling_params.get("structural_tag"))

        # The original input must still fit Walle's normal size limit.
        values[1] += "b" * 11
        for level in ("lite", "loose"):
            with self.subTest(level=level):
                self.internal_request = None
                response = self._responses_text_format(
                    schema, schema_validation_level=level
                )
                self.assertIsNone(self.internal_request)
                self.assertEqual(response.status_code, 400)
                self.assertIn("size", response.body.decode())

    def test_annotated_nullable_containers_keep_their_constraints(self):
        schema = {
            "type": "object",
            "properties": {
                "record": {
                    "type": ["null", "object"],
                    "readOnly": True,
                    "$comment": "optional record",
                    "properties": {
                        "values": {
                            "type": ["array", "null"],
                            "items": {"type": "string"},
                            "deprecated": True,
                            "writeOnly": False,
                        }
                    },
                    "required": ["values"],
                    "additionalProperties": False,
                }
            },
            "required": ["record"],
        }
        self._responses_text_format(schema)
        self._assert_grammar(
            accepts=(
                '{"record":null}' + RESPONSE_CLOSE,
                '{"record":{"values":["x"]}}' + RESPONSE_CLOSE,
            ),
            rejects=(
                '{"record":"wrong"}' + RESPONSE_CLOSE,
                '{"record":{}}' + RESPONSE_CLOSE,
                '{"record":{"values":[1]}}' + RESPONSE_CLOSE,
            ),
        )
        kwargs = self.serving.tokenizer_manager.tokenizer.apply_chat_template.call_args.kwargs
        self.assertEqual(kwargs["response_format"]["json_schema"]["schema"], schema)

    def test_json_answer_grammar_covers_thinking_and_streamed_content(self):
        manager = self.serving.tokenizer_manager
        manager.server_args.reasoning_parser = "kimi_k3"
        self.serving = OpenAIServingResponses(manager, self.serving.template_manager)
        answer = '{"n":1}'
        output = "plan" + THINK_CLOSE + RESPONSE_OPEN + answer + RESPONSE_CLOSE

        async def generate(request, raw_request=None):
            self.internal_request = request
            for i in range(1, len(output) + 1):
                chunk = engine_chunk(
                    output[:i], completion_tokens=i, finish=i == len(output)
                )
                chunk["meta_info"]["weight_version"] = "default"
                yield chunk

        manager.generate_request = generate
        schema = {
            "type": "object",
            "properties": {"n": {"type": "integer"}},
            "required": ["n"],
        }
        response = self._responses_text_format(schema, stream=True)
        events = event_payloads(_run(collect_stream_events(response.body_iterator)))
        self.assertEqual(events[-1]["type"], "response.completed")
        message = next(
            item
            for item in events[-1]["response"]["output"]
            if item["type"] == "message"
        )
        self.assertEqual(message["content"][0]["text"], answer)
        self.assertEqual(
            "".join(
                e["delta"] for e in events if e["type"] == "response.output_text.delta"
            ),
            answer,
        )
        self.assertEqual(
            [e["text"] for e in events if e["type"] == "response.output_text.done"],
            [answer],
        )
        self.assertTrue(self.internal_request.require_reasoning)
        params = self.internal_request.sampling_params
        self.assertTrue(get_request_reasoning_in_grammar(params.get("custom_params")))
        compiled = _COMPILER.compile_structural_tag(params["structural_tag"])
        self.assertTrue(_token_accepts(compiled, output))
        self.assertFalse(
            _token_accepts(
                compiled, THINK_CLOSE + RESPONSE_OPEN + '{"n":false}' + RESPONSE_CLOSE
            )
        )
        self.assertFalse(
            GrammarMatcher(compiled).accept_string('{"n":"bad"}' + RESPONSE_CLOSE)
        )

    def test_json_message_stop_inside_string_is_incomplete(self):
        manager = self.serving.tokenizer_manager
        manager.server_args.reasoning_parser = "kimi_k3"
        self.serving = OpenAIServingResponses(manager, self.serving.template_manager)
        schema = {
            "type": "object",
            "properties": {"v": {"type": "string"}},
            "required": ["v"],
        }
        # The scheduler removes a matched stop sequence before parsing. The
        # same marker spelled with ordinary tokens survives as literal text.
        partial = '{"v":"A' + RESPONSE_CLOSE
        answer = partial + MESSAGE_CLOSE + 'B"}'
        stop = {"type": "stop", "matched": MESSAGE_CLOSE, "stop_excluded": True}
        length_details = {"reason": "max_output_tokens"}

        async def generate(request, raw_request=None):
            output = "plan" + THINK_CLOSE + RESPONSE_OPEN + body
            for end in (len(output) - 1, len(output)):
                final = end == len(output)
                chunk = engine_chunk(output[:end], completion_tokens=end, finish=final)
                chunk["meta_info"]["weight_version"] = "default"
                if final:
                    chunk["meta_info"]["finish_reason"] = finish_reason
                yield chunk

        manager.generate_request = generate
        for stream, (body, finish_reason, expected, status, details) in product(
            (True, False),
            (
                (partial, stop, partial, "incomplete", None),
                (partial, {"type": "length"}, partial, "incomplete", length_details),
                (answer + RESPONSE_CLOSE, stop, answer, "completed", None),
            ),
        ):
            with self.subTest(stream=stream, status=status, reason=finish_reason):
                result = self._responses_text_format(schema, stream=stream)
                if stream:
                    events = event_payloads(
                        _run(collect_stream_events(result.body_iterator))
                    )
                    self.assertEqual(events[-1]["type"], f"response.{status}")
                    final = events[-1]["response"]
                    self.assertEqual(
                        [
                            e["item"]["status"]
                            for e in events
                            if e["type"] == "response.output_item.done"
                            and e["item"]["type"] == "message"
                        ],
                        [status],
                    )
                else:
                    final = result.model_dump()
                self.assertEqual(final["status"], status)
                self.assertEqual(final.get("incomplete_details"), details)
                message = next(i for i in final["output"] if i["type"] == "message")
                self.assertEqual(message["status"], status)
                self.assertEqual(message["content"][0]["text"], expected)

    def test_channel_markers_in_json_strings_are_data(self):
        manager = self.serving.tokenizer_manager
        manager.server_args.reasoning_parser = "kimi_k3"
        self.serving = OpenAIServingResponses(manager, self.serving.template_manager)
        schema = {
            "type": "object",
            "properties": {"s": {"type": "string"}},
            "required": ["s"],
        }
        literal = (
            'a"\\'
            + RESPONSE_CLOSE
            + RESPONSE_OPEN
            + THINK_OPEN
            + THINK_CLOSE
            + TOOLS_OPEN
            + RESPONSE_CLOSE
            + MESSAGE_CLOSE
            + "b"
        )
        answer = json.dumps({"s": literal})
        output = "plan" + THINK_CLOSE + RESPONSE_OPEN + answer + RESPONSE_CLOSE

        async def generate(request, raw_request=None):
            self.internal_request = request
            for end in ends:
                chunk = engine_chunk(
                    output[:end], completion_tokens=end, finish=end == len(output)
                )
                chunk["meta_info"]["weight_version"] = "default"
                yield chunk

        manager.generate_request = generate
        for stream, ends in (
            (False, [len(output)]),
            (True, [len(output)]),
            (True, range(1, len(output) + 1)),
        ):
            with self.subTest(stream=stream, chunks=len(ends)):
                response = self._responses_text_format(schema, stream=stream)
                if stream:
                    events = event_payloads(
                        _run(collect_stream_events(response.body_iterator))
                    )
                    self.assertEqual(events[-1]["type"], "response.completed")
                    self.assertEqual(
                        "".join(
                            e["delta"]
                            for e in events
                            if e["type"] == "response.output_text.delta"
                        ),
                        answer,
                    )
                    self.assertEqual(
                        [
                            e["text"]
                            for e in events
                            if e["type"] == "response.output_text.done"
                        ],
                        [answer],
                    )
                    final = events[-1]["response"]
                else:
                    final = response.model_dump()
                msg = next(
                    item for item in final["output"] if item["type"] == "message"
                )
                self.assertEqual(msg["content"][0]["text"], answer)
                params = self.internal_request.sampling_params
                self.assertNotIn(TOOLS_OPEN, params.get("stop") or [])
                compiled = _COMPILER.compile_structural_tag(params["structural_tag"])
                self.assertTrue(_token_accepts(compiled, output))

    def test_reference_into_a_nullable_container_keeps_its_target(self):
        schema = {
            "type": "object",
            "properties": {
                "a/b": {"type": ["null", "array"], "items": {"type": "integer"}},
                "n": {"$ref": "#/properties/a~1b/items"},
            },
            "required": ["a/b", "n"],
            "additionalProperties": False,
        }
        self._responses_text_format(schema)
        self._assert_grammar(
            accepts=('{"a/b":null,"n":1}' + RESPONSE_CLOSE,),
            rejects=('{"a/b":null,"n":"wrong"}' + RESPONSE_CLOSE,),
        )

    def test_anthropic_messages(self):
        anthropic = AnthropicServing(self.serving)
        for stream in (False, True):
            with self.subTest(stream=stream):
                request = AnthropicMessagesRequest.model_validate(
                    self._anthropic_body(_REJECTED, stream=stream)
                )
                response = _run(anthropic.handle_messages(request, Mock(headers={})))
                self.assertEqual(response.status_code, 400)
                payload = json.loads(response.body)
                self.assertEqual(payload["error"]["type"], "invalid_request_error")
                self.assertIn(_REJECTION, payload["error"]["message"])
        self.assertIsNone(self.internal_request)

        request = AnthropicMessagesRequest.model_validate(self._anthropic_body(_SERVED))
        _run(anthropic.handle_messages(request, Mock(headers={})))
        self._assert_grammar()

    def test_anthropic_count_tokens(self):
        """The prompt includes the client's tool schema even when generation rejects it."""
        anthropic = AnthropicServing(self.serving)
        tokenizer = self.serving.tokenizer_manager.tokenizer
        for parameters in (_REJECTED, _SERVED):
            with self.subTest(parameters=parameters):
                body = self._anthropic_body(parameters)
                body.pop("max_tokens")
                request = AnthropicCountTokensRequest.model_validate(body)
                response = _run(
                    anthropic.handle_count_tokens(request, Mock(headers={}))
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(json.loads(response.body), {"input_tokens": 2})
                (tool,) = tokenizer.apply_chat_template.call_args.kwargs["tools"]
                self.assertEqual(tool["function"]["parameters"], parameters)

    def test_tokenize(self):
        """Tokenize renders through the tool grammar builder as well."""
        rejected = self._tokenize(_REJECTED)
        self.assertEqual(rejected.status_code, 400)
        self.assertIn(_REJECTION, json.loads(rejected.body)["message"])
        served = self._tokenize(_SERVED)
        self.assertIsInstance(served, TokenizeResponse)
        self.assertEqual(served.tokens, [1, 2])

    def test_parameter_strict_level_enforces_non_strict_tools(self):
        """Parameter-level strictness also validates and constrains a strict=False tool."""
        with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.PARAMETER):
            response = self._chat(_tool(_REJECTED, strict=False))
            self.assertIsNone(
                self.internal_request, "Rejected schema reached generation"
            )
            self.assertEqual(response.status_code, 400)
            self.assertIn(_REJECTION, response.body.decode())

            self._chat(_tool(_SERVED, strict=False))
            self._assert_grammar()

    def test_each_strict_tool_uses_its_own_canonical_schema(self):
        self._chat(_tool(_SERVED), _tool(_object_schema(), name="g"))
        boolean = _argument("a", "boolean", "true")
        string = _argument("a", "string", "hello")
        self._assert_grammar(
            accepts=(_call(boolean), _call(string, tool="g")),
            rejects=(_call(string), _call(boolean, tool="g")),
        )

    def test_other_tool_parsers_constrain_the_raw_schema(self):
        """K3 drops const during normalization. K2 still enforces it on the wire."""
        parameters = {
            "type": "object",
            "properties": {"n": {"type": "integer", "const": 7}},
            "required": ["n"],
        }
        self._chat(_tool(parameters))
        self._assert_grammar(
            accepts=(_call(_argument("n", "number", "8")),), rejects=()
        )

        self.serving.tool_call_parser = "kimi_k2"
        self._chat(_tool(parameters))

        def k2_call(value):
            return (
                "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0"
                f'<|tool_call_argument_begin|>{{"n":{value}}}'
                "<|tool_call_end|><|tool_calls_section_end|>"
            )

        self._assert_grammar(accepts=(k2_call(7),), rejects=(k2_call(8),))

    def test_walle_sees_the_original_schema(self):
        """Walle lite alone decides, on the schema the client sent: no metaschema
        pre-check and no rewriting of type aliases such as "varchar"."""

        def schema(**prop):
            return {"type": "object", "properties": {"a": prop}}

        cases = {
            "varchar": (schema(type="varchar"), "invalid type"),
            "min_length_-1": (schema(type="string", minLength=-1), None),
            "title_123": ({**schema(type="string", title=123), "title": 123}, None),
        }
        anthropic = AnthropicServing(self.serving)
        for case, (parameters, rejection) in cases.items():
            routes = {
                "chat": lambda: self._chat(_tool(parameters)),
                "anthropic": lambda: _run(
                    anthropic.handle_messages(
                        AnthropicMessagesRequest.model_validate(
                            self._anthropic_body(parameters)
                        ),
                        Mock(headers={}),
                    )
                ),
                "tokenize": lambda: self._tokenize(parameters),
            }
            for route, call in routes.items():
                with self.subTest(case=case, route=route):
                    self.internal_request = None
                    response = call()
                    if rejection is None:
                        if route == "tokenize":
                            self.assertIsInstance(response, TokenizeResponse)
                        else:
                            self.assertIsNotNone(self.internal_request)
                        continue
                    self.assertEqual(response.status_code, 400)
                    body = json.loads(response.body)
                    message = body.get("message") or body["error"]["message"]
                    self.assertIn(_REJECTION, message)
                    self.assertIn(f"At path 'properties.a': {rejection}>", message)
                    self.assertIsNone(self.internal_request)

    def test_tool_parameters_root_must_be_an_object(self):
        """The official API's own rule, measured: a non-empty parameters schema
        needs root type "object"; missing, null and {} mean no arguments.
        Anthropic is not covered: its request model fills in a missing root type."""

        def city_or_zip(key, kind):
            return {
                "type": "object",
                "properties": {key: {"type": kind}},
                "required": [key],
            }

        rejection = 'Invalid request: tools.function.parameters.type is required and must be "object"'
        cases = {
            "missing": ({}, None),
            "empty": ({"parameters": {}}, None),
            "null": ({"parameters": None}, None),
            "root_anyof": (
                {
                    "parameters": {
                        "anyOf": [
                            city_or_zip("city", "string"),
                            city_or_zip("zip", "integer"),
                        ]
                    }
                },
                rejection,
            ),
            "properties_only": (
                {"parameters": {"properties": {"city": {"type": "string"}}}},
                rejection,
            ),
            "type_object": ({"parameters": {"type": "object"}}, None),
            "type_array": (
                {"parameters": {"type": "array"}},
                'Invalid request: tools.function.parameters.type must be "object", got array',
            ),
            "type_object_or_null": (
                {"parameters": {"type": ["object", "null"]}},
                'Invalid request: tools.function.parameters.type must be "object", got [object null]',
            ),
        }
        tokenize = OpenAIServingTokenize(self.serving.tokenizer_manager)
        tokenize.chat_serving = self.serving
        self.serving.tokenizer_manager.tokenizer.model_max_length = 4096
        for case, (fields, expected) in cases.items():
            function = {"name": "f", **fields}
            body = {
                "model": "x",
                "messages": [{"role": "user", "content": "Call f."}],
                "tools": [{"type": "function", "function": function}],
            }
            routes = {
                "chat": lambda: _run(
                    self.serving.handle_request(
                        ChatCompletionRequest.model_validate(body), Mock(headers={})
                    )
                ),
                "responses": lambda: _run(
                    self.serving.create_responses(
                        ResponsesRequest(
                            model="x",
                            input="Call f.",
                            store=False,
                            tools=[{"type": "function", **function}],
                        )
                    )
                ),
                "tokenize": lambda: _run(
                    tokenize._handle_non_streaming_request(
                        request := TokenizeRequest.model_validate(body), request, None
                    )
                ),
            }
            for route, call in routes.items():
                with self.subTest(case=case, route=route):
                    self.internal_request = None
                    response = call()
                    if expected is None:
                        if route == "tokenize":
                            self.assertIsInstance(response, TokenizeResponse)
                        else:
                            self.assertIsNotNone(self.internal_request)
                        continue
                    self.assertEqual(response.status_code, 400)
                    body_json = json.loads(response.body)
                    message = body_json.get("message") or body_json["error"]["message"]
                    self.assertEqual(message, expected)
                    self.assertIsNone(self.internal_request)

    def test_walle_lite_gate_regressions_over_real_walle(self):
        """Real Walle v0.1.19 validate_schema(lite) gate at Chat Completions:
        - Case 1 (bad_circular) in response_format.json_schema (strict=True/False) -> 400
        - Case 2 (AlimailRecipient broken #/defs/ ref) in tools (strict=None/False) -> 400
        - uniqueItems: true in response_format.json_schema -> accepted and stripped
        """
        bad_circular_cases = {
            "root_definitions": {
                "$ref": "#/definitions/Self",
                "definitions": {"Self": {"$ref": "#/definitions/Self"}},
            },
            "nested_defs": {
                "type": "object",
                "properties": {"self": {"$ref": "#/$defs/Self"}},
                "required": ["self"],
                "$defs": {
                    "Self": {
                        "type": "object",
                        "properties": {"self": {"$ref": "#/$defs/Self"}},
                        "required": ["self"],
                    }
                },
            },
        }
        for name, bad_circular in bad_circular_cases.items():
            for strict in (True, False):
                with self.subTest(case=f"bad_circular_{name}", strict=strict):
                    self.internal_request = None
                    resp = self._chat_response_format(bad_circular, strict=strict)
                    self.assertEqual(resp.status_code, 400)
                    self.assertIn("infinite recursion", resp.body.decode())
                    self.assertIsNone(self.internal_request)

        alimail_broken_ref = {
            "type": "object",
            "properties": {
                "message": {
                    "type": "object",
                    "properties": {
                        "bccRecipients": {
                            "type": "array",
                            "items": {"$ref": "#/defs/AlimailRecipient"},
                        }
                    },
                }
            },
            "$defs": {
                "AlimailRecipient": {
                    "type": "object",
                    "properties": {"email": {"type": "string"}},
                }
            },
        }
        for strict in (None, False):
            with self.subTest(case="alimail_broken_ref", strict=strict):
                self.internal_request = None
                resp = self._chat(
                    _tool(alimail_broken_ref, name="send_mail", strict=strict)
                )
                self.assertEqual(resp.status_code, 400)
                self.assertIn("#/$defs/", resp.body.decode())
                self.assertIsNone(self.internal_request)

        unique_items = {
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "uniqueItems": True,
                }
            },
            "required": ["tags"],
        }
        self.internal_request = None
        self._chat_response_format(unique_items, strict=True)
        self.assertIsNotNone(self.internal_request)
        tag = json.loads(self.internal_request.sampling_params["structural_tag"])
        embedded = tag["format"]["elements"][0]["elements"][0]["content"]["json_schema"]
        self.assertEqual(
            embedded,
            {
                "type": "object",
                "properties": {
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["tags"],
            },
        )


class TestKimiK3ToolSchemaErrors(_ToolSchemaServingTest):
    def setUp(self):
        # These cases inject worker failures after startup.
        with patch("sglang.srt.entrypoints.openai.serving_chat.check_walle_installed"):
            super().setUp()

    def _every_route(self):
        anthropic = AnthropicServing(self.serving)
        count_body = self._anthropic_body(_SERVED)
        count_body.pop("max_tokens")

        def messages(stream):
            request = AnthropicMessagesRequest.model_validate(
                self._anthropic_body(_SERVED, stream=stream)
            )
            return _run(anthropic.handle_messages(request, Mock(headers={})))

        responses = {
            "chat": self._chat(_tool(_SERVED)),
            "responses": self._responses(_SERVED),
            "anthropic": messages(False),
            "anthropic_stream": messages(True),
            "count_tokens": _run(
                anthropic.handle_count_tokens(
                    AnthropicCountTokensRequest.model_validate(count_body),
                    Mock(headers={}),
                )
            ),
            "tokenize": self._tokenize(_SERVED),
        }
        return {
            route: (response.status_code, json.loads(response.body))
            for route, response in responses.items()
        }

    def test_empty_parameters_are_valid(self):
        pool = self._mock_worker_pool()
        pool.canonical.return_value = WalleReply(canonical="{}")
        self._chat(_tool({}))
        self._assert_grammar(accepts=(_call(),), rejects=())

    def test_cached_rejection_precedes_queue_timeout(self):
        """A known rejection returns 400 even when a preceding cache miss would time out."""
        pool = self._mock_worker_pool()
        pool.canonical.return_value = WalleReply(error="infinite recursion")
        self.assertEqual(self._chat(_tool(_REJECTED, name="seed")).status_code, 400)

        pool.canonical.side_effect = WalleBusyError(
            "no schema validator became free within 2 s"
        )
        b = _tool(_SERVED, name="B")
        response = self._chat(
            _tool(_SERVED, name="ignored", strict=False), b, _tool(_REJECTED, name="A")
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            json.loads(response.body)["error"]["message"],
            _REJECTION + "infinite recursion>",
        )

        self.assertEqual(self._chat(b).status_code, 503)
        self.assertIsNone(self.internal_request)

    def test_repeated_worker_crashes_return_503_until_recovery(self):
        """After the pool exhausts its retry, the same schema can succeed on a later request."""
        pool = self._mock_worker_pool()
        pool.canonical.side_effect = WalleCrashError(
            "the schema validator crashed on this schema"
        )
        response = self._chat(_tool(_SERVED))
        self.assertEqual(response.status_code, 503)
        self.assertIsNone(self.internal_request)

        pool.canonical.side_effect = None
        pool.canonical.return_value = WalleReply(
            canonical=json.dumps({**_SERVED, "required": ["a"]})
        )
        self._chat(_tool(_SERVED))
        self._assert_grammar()

    def test_execution_timeout_returns_503_and_does_not_poison_cache(self):
        """WalleTimeoutError returns 503 (not 400) for tools and response_format,
        and a subsequent request with the same schema succeeds."""
        pool = self._mock_worker_pool()
        pool.canonical.side_effect = WalleTimeoutError(
            "schema validation timed out after 3 s"
        )
        routes = {
            "chat_tool": self._chat(_tool(_SERVED)),
            "responses_tool": self._responses(_SERVED),
            "chat_rf": self._chat_response_format(_SERVED),
            "responses_rf": self._responses_text_format(_SERVED),
        }
        for route, resp in routes.items():
            self.assertEqual(resp.status_code, 503, route)
        self.assertIsNone(self.internal_request)

        canonical = {**_SERVED, "required": ["a"]}
        pool.canonical.side_effect = None
        pool.canonical.return_value = WalleReply(canonical=json.dumps(canonical))

        self._chat(_tool(_SERVED))
        self._assert_grammar()

        self.internal_request = None
        self._chat_response_format(_SERVED)
        self.assertIsNotNone(self.internal_request)
        tag = json.loads(self.internal_request.sampling_params["structural_tag"])
        embedded = tag["format"]["elements"][0]["elements"][0]["content"]["json_schema"]
        self.assertEqual(embedded, canonical)

    def test_busy_walle_is_503_not_400(self):
        """No idle walle worker within the queue timeout is overload, not a bad
        schema: the client should retry the same request."""
        busy = WalleBusyError("no schema validator became free within 2 s")
        with patch.object(_WalleSchemaResolver, "verdicts", side_effect=busy):
            routes = self._every_route()
        self.assertEqual(routes.pop("count_tokens"), (200, {"input_tokens": 2}))
        self.assertEqual(
            {route: status for route, (status, _) in routes.items()},
            dict.fromkeys(routes, 503),
        )
        self.assertEqual(routes["anthropic"][1]["error"]["type"], "overloaded_error")
        self.assertEqual(routes["responses"][1]["error"]["type"], "server_error")
        self.assertIsNone(self.internal_request)

    def test_walle_failing_to_start_returns_uncached_503(self):
        """Each route can retry a schema after its validator fails to start."""
        with (
            patch.object(kimi_k3_tool_schema, "_PROCESS_WALLE_RESOLVER", None),
            patch.object(kimi_k3_tool_schema, "_PROCESS_VERDICT_CACHE", None),
            patch.object(
                kimi_k3_tool_schema._WalleWorker,
                "start",
                side_effect=RuntimeError("worker unavailable"),
            ),
        ):
            routes = self._every_route()
        self.assertEqual(routes.pop("count_tokens"), (200, {"input_tokens": 2}))
        for route, (status, body) in routes.items():
            with self.subTest(route=route):
                self.assertEqual(status, 503)
                self.assertIn("worker unavailable", str(body))
        self.assertIsNone(self.internal_request)

    def test_unexpected_resolver_error_returns_500(self):
        broken = RuntimeError("unexpected resolver error")
        with patch.object(_WalleSchemaResolver, "verdicts", side_effect=broken):
            routes = self._every_route()
        self.assertEqual(routes.pop("count_tokens"), (200, {"input_tokens": 2}))
        self.assertEqual(
            {route: status for route, (status, _) in routes.items()},
            dict.fromkeys(routes, 500),
        )
        self.assertEqual(routes["anthropic"][1]["error"]["type"], "api_error")
        self.assertIsNone(self.internal_request)


class TestKimiK3NonStrictAndResponseFormatValidation(_ToolSchemaServingTest):
    """Non-strict tools and response_format.json_schema across every entry point."""

    _RAW_RF = {
        "type": "object",
        "properties": {"n": {"type": "integer", "const": 7}},
        "required": ["n"],
    }
    _CANONICAL_RF = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
    }

    def setUp(self):
        with patch("sglang.srt.entrypoints.openai.serving_chat.check_walle_installed"):
            super().setUp()
        self.serving.chat_encoding_spec = "kimi_k3"
        self.serving.tool_call_parser = "kimi_k3"

    def _mock_walle_canonical(self, canonical):
        pool = self._mock_worker_pool()
        pool.canonical.side_effect = lambda text, level, for_response: (
            WalleReply(error="infinite recursion")
            if "#/$defs/N" in text
            else WalleReply(canonical=json.dumps(canonical))
        )
        return pool

    def test_non_strict_tools_validated_without_rewriting_prompt_or_strict_grammar(
        self,
    ):
        """strict=False and strict=None tools are validated by Walle (400 on
        rejection), while accepted ones keep the original prompt and non-strict
        argument grammar."""
        repaired = {"type": "object", "properties": {"n": {"type": "integer"}}}
        raw = {"type": "object", "properties": {"n": {"type": "integer", "const": 7}}}
        self._mock_walle_canonical(repaired)
        for strict in (False, None):
            with self.subTest(strict=strict, case="rejected"):
                self.internal_request = None
                resp = self._chat(_tool(_REJECTED, strict=strict))
                self.assertEqual(resp.status_code, 400)
                self.assertIn(_REJECTION, resp.body.decode())
                self.assertIsNone(self.internal_request)

            with self.subTest(strict=strict, case="accepted"):
                self.internal_request = None
                self._chat(_tool(raw, strict=strict))
                self.assertIsNotNone(self.internal_request)
                rendered = self.serving.tokenizer_manager.tokenizer.apply_chat_template.call_args.kwargs[
                    "tools"
                ]
                self.assertEqual(rendered[0]["function"]["parameters"], raw)
                self._assert_grammar(
                    accepts=(_call(_argument("n", "string", "not-an-int")),),
                    rejects=(),
                )

    def test_response_format_validated_for_chat_and_responses_across_strict_modes(self):
        """Both routes render the raw schema and validate all strict modes.
        Only Chat permits strict=False to disable the answer grammar."""
        self._mock_walle_canonical(self._CANONICAL_RF)
        routes = (
            ("chat", self._chat_response_format, "response_format.json_schema"),
            ("responses", self._responses_text_format, "text.format"),
        )
        for route, call, field_name in routes:
            for strict in (True, None, False):
                with self.subTest(route=route, strict=strict, case="rejected"):
                    self.internal_request = None
                    resp = call(_REJECTED, strict=strict)
                    self.assertEqual(resp.status_code, 400)
                    self.assertIn(
                        f"Invalid request: {field_name} is not a valid moonshot "
                        "flavored json schema, details: <",
                        resp.body.decode(),
                    )
                    self.assertIsNone(self.internal_request)

                with self.subTest(route=route, strict=strict, case="accepted"):
                    self.internal_request = None
                    call(self._RAW_RF, strict=strict)
                    self.assertIsNotNone(self.internal_request)
                    params = self.internal_request.sampling_params
                    self.assertIsNone(params.get("json_schema"))
                    template_kwargs = self.serving.tokenizer_manager.tokenizer.apply_chat_template.call_args.kwargs
                    expected = {"name": "answer", "schema": self._RAW_RF}
                    if route == "responses":
                        expected["description"] = "Structured answer"
                    if strict is not None:
                        expected["strict"] = strict
                    self.assertEqual(
                        template_kwargs.get("response_format"),
                        {"type": "json_schema", "json_schema": expected},
                    )
                    if route == "chat" and strict is False:
                        self.assertIsNone(params.get("structural_tag"))
                    else:
                        tag = json.loads(params["structural_tag"])
                        embedded = tag["format"]["elements"][0]["elements"][0][
                            "content"
                        ]["json_schema"]
                        self.assertEqual(embedded, self._CANONICAL_RF)

    def test_response_format_validated_for_anthropic_and_tokenize(self):
        """Anthropic output_config.format and Tokenize response_format validate
        via Walle and feed the canonical schema into the K3 grammar."""
        self._mock_walle_canonical(self._CANONICAL_RF)
        for stream in (False, True):
            with self.subTest(route="anthropic", stream=stream, case="rejected"):
                self.internal_request = None
                resp = self._anthropic_output_config(_REJECTED, stream=stream)
                self.assertEqual(resp.status_code, 400)
                payload = json.loads(resp.body)
                self.assertEqual(payload["error"]["type"], "invalid_request_error")
                self.assertIn(
                    "response_format.json_schema is not a valid",
                    payload["error"]["message"],
                )
                self.assertIsNone(self.internal_request)

        self.internal_request = None
        self._anthropic_output_config(self._RAW_RF, stream=False)
        self.assertIsNotNone(self.internal_request)
        tag = json.loads(self.internal_request.sampling_params["structural_tag"])
        embedded = tag["format"]["elements"][0]["elements"][0]["content"]["json_schema"]
        self.assertEqual(embedded, self._CANONICAL_RF)

        for strict in (True, False):
            rf_bad = {
                "type": "json_schema",
                "json_schema": {"name": "a", "schema": _REJECTED, "strict": strict},
            }
            rf_ok = {
                "type": "json_schema",
                "json_schema": {"name": "a", "schema": self._RAW_RF, "strict": strict},
            }
            with self.subTest(route="tokenize", strict=strict):
                rejected = self._tokenize(response_format=rf_bad)
                self.assertEqual(rejected.status_code, 400)
                self.assertIn(
                    "response_format.json_schema is not a valid",
                    rejected.body.decode(),
                )
                ok = self._tokenize(response_format=rf_ok)
                self.assertIsInstance(ok, TokenizeResponse)

    def test_response_format_busy_and_crash_return_503(self):
        """Worker busy, timeout, or crash on response_format returns 503 across routes."""
        for exc in (
            WalleBusyError("no schema validator became free within 2 s"),
            WalleTimeoutError("schema validation timed out after 3 s"),
            WalleCrashError("the schema validator crashed on this schema"),
        ):
            with (
                self.subTest(exc=type(exc).__name__),
                patch.object(_WalleSchemaResolver, "verdicts", side_effect=exc),
            ):
                routes = {
                    "chat": self._chat_response_format(_SERVED),
                    "responses": self._responses_text_format(_SERVED),
                    "anthropic": self._anthropic_output_config(_SERVED, stream=False),
                    "anthropic_stream": self._anthropic_output_config(
                        _SERVED, stream=True
                    ),
                    "tokenize": self._tokenize(
                        response_format={
                            "type": "json_schema",
                            "json_schema": {
                                "name": "a",
                                "schema": _SERVED,
                                "strict": True,
                            },
                        }
                    ),
                }
                for route, resp in routes.items():
                    self.assertEqual(resp.status_code, 503, route)
                self.assertIsNone(self.internal_request)

    def test_frame_json_response_fails_closed_without_canonical_schema(self):
        """Skipping _resolve_kimi_k3_tool_schemas must raise
        KimiK3ToolSchemaInternalError rather than constraining a raw schema,
        while json_object (require_canonical_schema=False) still succeeds."""
        raw = {
            "type": "object",
            "properties": {"n": {"type": "integer", "const": 7}},
            "required": ["n"],
        }
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Return JSON."}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": raw, "strict": True},
            },
        )
        with self.assertRaises(KimiK3ToolSchemaInternalError):
            self.serving._convert_to_internal_request(request, Mock(headers={}))

        # json_object on Responses calls _frame_kimi_k3_json_response with
        # canonical_schema=None and require_canonical_schema=False.
        json_obj_params = {"json_schema": '{"type": "object"}'}
        self.serving._frame_kimi_k3_json_response(
            json_obj_params,
            tool_call_constraint=None,
            require_reasoning=False,
            canonical_schema=None,
            require_canonical_schema=False,
        )
        self.assertIsNone(json_obj_params.get("json_schema"))
        self.assertIn("structural_tag", json_obj_params)

    def test_canonical_response_schema_survives_pickle(self):
        """PrivateAttr _kimi_k3_canonical_response_schema must survive pickle
        for process_request_preprocessor worker transfer."""
        import pickle

        canonical = {"type": "object", "properties": {"n": {"type": "integer"}}}
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "hi"}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "a",
                    "schema": {
                        "type": "object",
                        "properties": {"n": {"type": "integer", "const": 7}},
                    },
                    "strict": True,
                },
            },
        )
        request._kimi_k3_canonical_response_schema = canonical
        unpickled = pickle.loads(pickle.dumps(request))
        self.assertEqual(unpickled._kimi_k3_canonical_response_schema, canonical)


class TestKimiK3SchemaValidationLevel(_ToolSchemaServingTest):
    def setUp(self):
        with patch("sglang.srt.entrypoints.openai.serving_chat.check_walle_installed"):
            super().setUp()

    def test_every_entry_point_validates_at_the_requested_level(self):
        """schema_validation_level reaches walle from every route, for tools and
        response formats alike; a request without it gets the server default."""
        pool = self._mock_worker_pool()
        pool.canonical.side_effect = lambda text, level, for_response: (
            WalleReply(canonical=text)
            if level == "loose"
            else WalleReply(error=f"rejected at {level}")
        )
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        anthropic = AnthropicServing(self.serving)
        routes = {
            "chat_tools": lambda **fields: self._chat(_tool(schema), **fields),
            "chat_response_format": lambda **fields: self._chat_response_format(
                schema, **fields
            ),
            "responses_tools": lambda **fields: self._responses(schema, **fields),
            "responses_text_format": lambda **fields: self._responses_text_format(
                schema, **fields
            ),
            "messages_tools": lambda **fields: _run(
                anthropic.handle_messages(
                    AnthropicMessagesRequest.model_validate(
                        self._anthropic_body(schema, **fields)
                    ),
                    Mock(headers={}),
                )
            ),
            "messages_output_config": lambda **fields: self._anthropic_output_config(
                schema, **fields
            ),
            "tokenize": lambda **fields: self._tokenize(schema, **fields),
        }
        with envs.SGLANG_KIMI_K3_WALLE_LEVEL.override("ultra"):
            for route, call in routes.items():
                for level, rejection in (
                    (None, "rejected at ultra"),
                    ("strict", "rejected at strict"),
                    ("loose", None),
                ):
                    with self.subTest(route=route, level=level):
                        self.internal_request = None
                        fields = {"schema_validation_level": level} if level else {}
                        response = call(**fields)
                        if rejection is not None:
                            self.assertEqual(response.status_code, 400)
                            self.assertIn(rejection, response.body.decode())
                            self.assertIsNone(self.internal_request)
                        elif route == "tokenize":
                            self.assertIsInstance(response, TokenizeResponse)
                        else:
                            self.assertIsNotNone(self.internal_request)

    def test_each_rejection_logs_its_level_source_and_request_headers(self):
        """A rejected request logs one line with the walle level, whether the
        request or the server default chose it, and the whitelisted request
        headers, so a 400 can be traced to its caller; an accepted one logs none."""
        pool = self._mock_worker_pool()
        pool.canonical.side_effect = lambda text, level, for_response: (
            WalleReply(canonical=text)
            if level == "loose"
            else WalleReply(error=f"rejected at {level}")
        )
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        anthropic = AnthropicServing(self.serving)
        raw_request = Mock(headers={"x-request-id": "req-1", "x-other": "unlogged"})
        routes = {
            "chat_tools": lambda **fields: self._chat(
                _tool(schema), raw_request=raw_request, **fields
            ),
            "chat_response_format": lambda **fields: self._chat_response_format(
                schema, raw_request=raw_request, **fields
            ),
            "responses_tools": lambda **fields: self._responses(
                schema, raw_request=raw_request, **fields
            ),
            "responses_text_format": lambda **fields: self._responses_text_format(
                schema, raw_request=raw_request, **fields
            ),
            "messages_tools": lambda **fields: _run(
                anthropic.handle_messages(
                    AnthropicMessagesRequest.model_validate(
                        self._anthropic_body(schema, **fields)
                    ),
                    raw_request,
                )
            ),
            "messages_output_config": lambda **fields: self._anthropic_output_config(
                schema, raw_request=raw_request, **fields
            ),
        }
        # Unset and unknown fall back to the default; loose is accepted.
        expected = [("ultra", "default"), ("ultra", "default"), ("strict", "requested")]
        with (
            envs.SGLANG_KIMI_K3_WALLE_LEVEL.override("ultra"),
            patch.object(request_logger, "WHITELISTED_HEADERS", ["x-request-id"]),
        ):
            for route, call in routes.items():
                with self.subTest(route=route):
                    with self.assertLogs(serving_chat.logger, level="INFO") as logs:
                        for requested in (None, "unknown", "strict", "loose"):
                            fields = (
                                {"schema_validation_level": requested}
                                if requested
                                else {}
                            )
                            call(**fields)
                    rejections = [
                        record.getMessage()
                        for record in logs.records
                        if record.getMessage().startswith("Rejected schema")
                    ]
                    self.assertEqual(len(rejections), len(expected), rejections)
                    for line, (level, source) in zip(rejections, expected):
                        self.assertTrue(
                            line.startswith(
                                f"Rejected schema at walle level {level} ({source}), "
                                "headers={'x-request-id': 'req-1'}: Invalid request: "
                            ),
                            line,
                        )
                        self.assertIn(f"rejected at {level}", line)


class TestKimiK3WalleStartup(CustomTestCase):
    def test_only_k3_requires_the_pinned_walle_and_native_library(self):
        """Other Walle releases can silently loosen strict tool constraints."""
        reset_context()
        self.addCleanup(reset_context)
        for version, error in (
            ("0.1.16", r"requires Walle v0[.]1[.]19.*0[.]1[.]16"),
            ("0.1.20", r"requires Walle v0[.]1[.]19.*0[.]1[.]20"),
            # The pinned release without its native library fails in the probe worker.
            ("0.1.19", r"(?s)requires Walle v0[.]1[.]19.*libwalle[.]so"),
        ):
            with (
                self.subTest(version=version),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                (root / "walle").mkdir()
                (root / "walle/__init__.py").write_text(
                    'raise OSError("libwalle.so: cannot open shared object file")\n'
                )
                metadata = root / f"walle-{version}.dist-info"
                metadata.mkdir()
                (metadata / "METADATA").write_text(f"Name: walle\nVersion: {version}\n")
                pythonpath = os.pathsep.join(
                    filter(None, (directory, os.environ.get("PYTHONPATH")))
                )
                with (
                    patch.object(sys, "path", [directory, *sys.path]),
                    patch.dict(os.environ, {"PYTHONPATH": pythonpath}),
                ):
                    # A probe that passed earlier in this process is remembered.
                    kimi_k3_tool_schema._check_walle_worker_starts.cache_clear()
                    make_serving()
                    with self.assertRaisesRegex(RuntimeError, error):
                        make_serving(tool_call_parser="kimi_k3")

    def test_walle_disabled_skips_startup_check(self):
        """SGLANG_ENABLE_KIMI_K3_WALLE=0 lets K3 start even when walle is broken."""
        reset_context()
        self.addCleanup(reset_context)
        with (
            envs.SGLANG_ENABLE_KIMI_K3_WALLE.override(False),
            patch(
                "sglang.srt.entrypoints.openai.serving_chat.check_walle_installed",
                side_effect=RuntimeError("walle not installed"),
            ) as check_mock,
        ):
            make_serving(tool_call_parser="kimi_k3")
            check_mock.assert_not_called()

    def test_unknown_default_level_stops_k3_from_starting(self):
        """A typo in SGLANG_KIMI_K3_WALLE_LEVEL must fail startup, not validate
        every request at a level nobody chose."""
        reset_context()
        self.addCleanup(reset_context)
        with (
            envs.SGLANG_KIMI_K3_WALLE_LEVEL.override("medium"),
            patch("sglang.srt.entrypoints.openai.serving_chat.check_walle_installed"),
        ):
            with self.assertRaisesRegex(
                ValueError,
                "SGLANG_KIMI_K3_WALLE_LEVEL must be one of loose, lite, strict, "
                "ultra, got 'medium'",
            ):
                make_serving(tool_call_parser="kimi_k3")
            make_serving()
            with envs.SGLANG_ENABLE_KIMI_K3_WALLE.override(False):
                make_serving(tool_call_parser="kimi_k3")


class TestKimiK3WalleDisabledFallback(_ToolSchemaServingTest):
    """When SGLANG_ENABLE_KIMI_K3_WALLE=0, K3 skips Walle and passes raw schemas
    directly to grammar construction without raising KimiK3ToolSchemaInternalError."""

    def setUp(self):
        with patch("sglang.srt.entrypoints.openai.serving_chat.check_walle_installed"):
            super().setUp()
        self.serving.chat_encoding_spec = "kimi_k3"
        self.serving.tool_call_parser = "kimi_k3"

    def test_chat_and_responses_skip_walle_and_use_raw_schemas(self):
        raw_tool_params = {
            "type": "object",
            "properties": {"n": {"type": "integer", "const": 7}},
            "required": ["n"],
        }
        raw_rf_schema = {
            "type": "object",
            "properties": {"n": {"type": "integer", "const": 7}},
            "required": ["n"],
        }
        unreachable = AssertionError("walle must not be called when disabled")
        with (
            envs.SGLANG_ENABLE_KIMI_K3_WALLE.override(False),
            patch.object(
                kimi_k3_tool_schema, "_process_walle_resolver", side_effect=unreachable
            ),
        ):
            # Chat strict tool: skips Walle, uses raw schema (const: 7 enforced).
            self.internal_request = None
            self._chat(_tool(raw_tool_params, strict=True))
            self.assertIsNotNone(self.internal_request)
            self._assert_grammar(
                accepts=(_call(_argument("n", "number", "7")),),
                rejects=(_call(_argument("n", "number", "8")),),
            )

            # Chat response_format json_schema: skips Walle, uses raw schema without 500.
            self.internal_request = None
            self._chat_response_format(raw_rf_schema, strict=True)
            self.assertIsNotNone(self.internal_request)
            tag = json.loads(self.internal_request.sampling_params["structural_tag"])
            embedded = tag["format"]["elements"][0]["elements"][0]["content"][
                "json_schema"
            ]
            self.assertEqual(embedded, raw_rf_schema)

            # Responses text.format json_schema: skips Walle, uses raw schema without 500.
            self.internal_request = None
            self._responses_text_format(raw_rf_schema, strict=True)
            self.assertIsNotNone(self.internal_request)
            tag = json.loads(self.internal_request.sampling_params["structural_tag"])
            embedded = tag["format"]["elements"][0]["elements"][0]["content"][
                "json_schema"
            ]
            self.assertEqual(embedded, raw_rf_schema)


if __name__ == "__main__":
    unittest.main()
