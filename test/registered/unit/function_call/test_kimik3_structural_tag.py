import json
import logging
import sys
from unittest.mock import Mock, patch

import pytest
import xgrammar as xgr
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.entrypoints.openai.protocol import (
    AllowedToolChoice,
    ChatCompletionRequest,
    Function,
    Tool,
    ToolChoice,
    ToolChoiceFuncName,
)
from sglang.srt.environ import ToolStrictLevel, envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.kimi_k3_tool_schema import (
    resolve_kimi_k3_tool_schemas,
)
from sglang.srt.function_call.kimik3_detector import KimiK3Detector
from sglang.srt.function_call.kimik3_format import (
    ARGUMENT_CLOSE,
    CALL_CLOSE,
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    TOOLS_CLOSE,
    TOOLS_OPEN,
)
from sglang.srt.function_call.kimik3_structural_tag import (
    get_kimik3_auto_tool_call_structural_tag,
    get_kimik3_json_response_structural_tag,
    get_kimik3_structural_tag,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kimi_k3_tool_schema_utils import (
    run_on_tool_schema_loop,
    walle_installed,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

_CLOSE_TOKEN = "<|close|>"
_CLOSE_TOKEN_ID = 256
_TOKENIZER_INFO = xgr.TokenizerInfo(
    [bytes([token_id]) for token_id in range(256)] + [_CLOSE_TOKEN.encode()]
)
_TOKEN_COMPILER = xgr.GrammarCompiler(_TOKENIZER_INFO, cache_enabled=True)


def _tool(name="weather", strict=True):
    return Tool(
        type="function",
        function=Function(
            name=name,
            strict=strict,
            parameters={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "pattern": "[A-Z][A-Za-z ]+",
                    },
                    "days": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                    },
                    "unit": {
                        "type": ["string", "null"],
                        "enum": ["celsius", "fahrenheit", None],
                    },
                    "metadata": {
                        "type": "object",
                        "properties": {"source": {"type": "string"}},
                        "required": ["source"],
                        "additionalProperties": False,
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["city", "days"],
                "additionalProperties": False,
            },
        ),
    )


def _allowed_choice(mode="auto", names=("weather",)):
    return AllowedToolChoice.model_validate(
        {
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": mode,
                "tools": [
                    {"type": "function", "function": {"name": name}} for name in names
                ],
            },
        }
    )


def _argument(key, argument_type, value):
    return (
        f'<|open|>argument key="{key}" type="{argument_type}"<|sep|>'
        f"{value}{ARGUMENT_CLOSE}"
    )


def _call(name, index, *arguments):
    return (
        f'<|open|>call tool="{name}" index="{index}"<|sep|>'
        + "".join(arguments)
        + CALL_CLOSE
    )


def _tools_section(*calls):
    return TOOLS_OPEN + "".join(calls) + TOOLS_CLOSE


def _grammar(
    tools,
    tool_choice="auto",
    thinking_mode=False,
    parallel_tool_calls=True,
    response_channel_open=False,
    answer_prefilled=False,
):
    structural_tag = get_kimik3_structural_tag(
        tools,
        tool_choice=tool_choice,
        thinking_mode=thinking_mode,
        parallel_tool_calls=parallel_tool_calls,
        response_channel_open=response_channel_open,
        answer_prefilled=answer_prefilled,
    )
    return xgr.Grammar.from_structural_tag(structural_tag)


def _accepts(grammar, value):
    return _is_grammar_accept_string(grammar, value)


def _encode_with_close_token(value):
    token_ids = []
    start = 0
    while (index := value.find(_CLOSE_TOKEN, start)) != -1:
        token_ids.extend(value[start:index].encode())
        token_ids.append(_CLOSE_TOKEN_ID)
        start = index + len(_CLOSE_TOKEN)
    token_ids.extend(value[start:].encode())
    return token_ids


def _token_accepts(structural_tag, value):
    compiled = _TOKEN_COMPILER.compile_structural_tag(structural_tag)
    matcher = xgr.GrammarMatcher(compiled)
    for token_id in _encode_with_close_token(value):
        if not matcher.accept_token(token_id):
            return False
    return matcher.is_completed()


def _valid_weather_call(index=1):
    return _call(
        "weather",
        index,
        _argument("city", "string", "San Francisco"),
        _argument("days", "number", "3"),
        _argument("unit", "string", "celsius"),
        _argument("metadata", "object", '{"source":"forecast"}'),
        _argument("tags", "array", '["coastal","windy"]'),
    )


def test_strict_schema_accepts_native_xtml_values():
    grammar = _grammar([_tool()], tool_choice="required")

    assert _accepts(grammar, _tools_section(_valid_weather_call()))
    assert _accepts(
        grammar,
        _tools_section(
            _call(
                "weather",
                1,
                _argument("city", "string", "Paris"),
                _argument("days", "number", "1"),
            )
        ),
    )


@pytest.mark.parametrize(
    "arguments",
    [
        (_argument("city", "string", "paris"), _argument("days", "number", "3")),
        (
            _argument("city", "string", "Paris"),
            _argument("days", "number", "11"),
        ),
        (
            _argument("city", "number", "3"),
            _argument("days", "number", "3"),
        ),
        (
            _argument("city", "string", "Paris"),
            _argument("days", "number", "3"),
            _argument("unit", "string", "kelvin"),
        ),
        (
            _argument("city", "string", "Paris"),
            _argument("days", "number", "3"),
            _argument("tags", "array", "[coastal]"),
        ),
        (
            _argument("city", "string", "Paris"),
            _argument("days", "number", "3"),
            _argument("unknown", "string", "value"),
        ),
    ],
)
def test_strict_schema_rejects_invalid_parameters(arguments):
    grammar = _grammar([_tool()], tool_choice="required")

    assert not _accepts(grammar, _tools_section(_call("weather", 1, *arguments)))


def test_required_allows_response_prefix_but_requires_tools():
    grammar = _grammar([_tool()], tool_choice="required")
    response = "<|open|>response<|sep|>Checking.<|close|>response<|sep|>"

    assert _accepts(grammar, response + _tools_section(_valid_weather_call()))
    assert not _accepts(grammar, response)


def test_required_inside_an_open_response_channel_must_close_it_first():
    """With reasoning off the generation prompt leaves the response channel open.

    Free text there is a trap: the model answers in that channel, never reaches
    the tools section the grammar still requires, and so cannot stop either --
    generation runs to max_tokens with no tool call.
    """
    grammar = _grammar([_tool()], tool_choice="required", response_channel_open=True)
    call = _tools_section(_valid_weather_call())

    assert _accepts(grammar, RESPONSE_CLOSE + call)
    assert not _accepts(grammar, "Checking." + RESPONSE_CLOSE + call)
    assert not _accepts(grammar, call)
    assert not _accepts(grammar, RESPONSE_CLOSE)


def test_required_without_an_open_response_channel_is_unchanged():
    """Reasoning on: the model closes think itself, and a complete response block
    before the call stays legitimate."""
    grammar = _grammar([_tool()], tool_choice="required", response_channel_open=False)
    response = "<|open|>response<|sep|>Checking.<|close|>response<|sep|>"
    call = _tools_section(_valid_weather_call())

    assert _accepts(grammar, response + call)
    assert _accepts(grammar, call)
    assert not _accepts(grammar, response)


def test_required_rejects_message_close_before_tools():
    grammar = _grammar([_tool()], tool_choice="required")
    response = "<|open|>response<|sep|>Hi there!<|close|>response<|sep|>"

    assert not _accepts(grammar, response + MESSAGE_CLOSE)
    assert not _accepts(
        grammar, response + MESSAGE_CLOSE + _tools_section(_valid_weather_call())
    )
    assert _accepts(
        grammar, response + _tools_section(_valid_weather_call()) + MESSAGE_CLOSE
    )
    assert not _accepts(grammar, response + "<|close|>messagemessage<|sep|>")
    for near_miss in (
        "<|close|>Message<|sep|>",
        "<|close|>_message<|sep|>",
        TOOLS_CLOSE,
    ):
        assert not _accepts(grammar, response + near_miss)
    assert not _accepts(grammar, "<|open|>response<|sep|>Hi" + TOOLS_CLOSE)


_JSON_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "integer"}},
    "required": ["a"],
    "additionalProperties": False,
}


def _json_response_grammar(**kwargs):
    return xgr.Grammar.from_structural_tag(
        get_kimik3_json_response_structural_tag(_JSON_ANSWER_SCHEMA, **kwargs)
    )


def test_json_response_is_written_as_the_response_block():
    """A bare JSON grammar masks the markers around K3's answer; the model, kept
    from opening the block, drifts onto whitespace or into a string it cannot
    leave and generates until max_tokens."""
    grammar = _json_response_grammar()
    answer = '{"a": 1}'

    # After reasoning the model opens the block itself.
    assert _accepts(grammar, RESPONSE_OPEN + answer + RESPONSE_CLOSE + MESSAGE_CLOSE)
    assert _accepts(grammar, RESPONSE_OPEN + answer + RESPONSE_CLOSE)
    # Without reasoning the generation prompt already opened it.
    assert _accepts(grammar, answer + RESPONSE_CLOSE)
    assert not _accepts(grammar, RESPONSE_OPEN + '{"a": "x"}' + RESPONSE_CLOSE)
    assert not _accepts(grammar, RESPONSE_OPEN + answer)
    assert not _accepts(grammar, RESPONSE_OPEN + answer + RESPONSE_CLOSE + "a")


def test_json_response_frames_reasoning_and_caps_whitespace():
    answer = RESPONSE_OPEN + '{"a": 1}' + RESPONSE_CLOSE

    with_reasoning = _json_response_grammar(thinking_mode=True)
    assert _accepts(with_reasoning, "Plan the answer." + THINK_CLOSE + answer)
    assert not _accepts(with_reasoning, answer)

    capped = _json_response_grammar(max_whitespace_cnt=4)
    assert _accepts(capped, RESPONSE_OPEN + '{"a":  1}' + RESPONSE_CLOSE)
    assert not _accepts(
        capped, RESPONSE_OPEN + '{"a":' + " " * 8 + "1}" + RESPONSE_CLOSE
    )


def test_tool_choice_none_rejects_tools_section():
    grammar = _grammar([_tool()], tool_choice="none")
    plain = "<|open|>response<|sep|>Sunny.<|close|>response<|sep|>" + MESSAGE_CLOSE

    assert _accepts(grammar, plain)
    assert not _accepts(grammar, _tools_section(_valid_weather_call()) + MESSAGE_CLOSE)
    assert not _accepts(grammar, "<|open|>tools<|close|>message<|sep|>")
    assert not _accepts(grammar, "<|sep|><|close|>tools<|sep|>" + MESSAGE_CLOSE)
    assert not _accepts(grammar, "")
    for blank in ("", " ", "\n\n"):
        empty = f"<|open|>response<|sep|>{blank}<|close|>response<|sep|>"
        assert not _accepts(grammar, empty + MESSAGE_CLOSE)
    for text in ("é", "👋 hi", "<b>bold</b>", "x"):
        response = f"<|open|>response<|sep|>{text}<|close|>response<|sep|>"
        assert _accepts(grammar, response)
    assert not _accepts(grammar, "<|open|>response<|sep|>x<|close|>Message<|sep|>")
    assert _accepts(
        grammar, "<|open|>response<|sep|>- **a** é\n<b><|close|>response<|sep|>"
    )


def test_auto_allows_plain_response_or_multiple_tool_calls():
    grammar = _grammar([_tool(), _tool("forecast")])
    plain = (
        "<|open|>response<|sep|>No tool needed."
        "<|close|>response<|sep|><|close|>message<|sep|>"
    )
    calls = _tools_section(
        _valid_weather_call(),
        _call(
            "forecast",
            2,
            _argument("city", "string", "London"),
            _argument("days", "number", "2"),
        ),
    )

    assert _accepts(grammar, plain)
    assert _accepts(grammar, calls)


def test_named_tool_choice_forces_only_the_selected_tool():
    grammar = _grammar(
        [_tool(), _tool("forecast")],
        tool_choice=ToolChoice(function=ToolChoiceFuncName(name="forecast")),
    )
    forecast_call = _call(
        "forecast",
        1,
        _argument("city", "string", "London"),
        _argument("days", "number", "2"),
    )

    assert _accepts(grammar, _tools_section(forecast_call))
    assert not _accepts(grammar, _tools_section(_valid_weather_call()))


@pytest.mark.parametrize("mode", ["auto", "required"])
def test_allowed_tools_constrains_names_without_making_parameters_strict(mode):
    tools = [_tool(name, strict=False) for name in ("weather", "forecast", "search")]
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "Weather?"}],
        tools=tools,
        tool_choice={
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": mode,
                "tools": [
                    {"type": "function", "function": {"name": name}}
                    for name in ("weather", "forecast")
                ],
            },
        },
    )
    with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.OFF):
        constraint = FunctionCallParser(
            tools=tools, tool_call_parser="kimi_k3"
        ).get_structure_constraint(request.tool_choice)
    assert constraint is not None
    assert constraint[0] == "structural_tag"
    grammar = xgr.Grammar.from_structural_tag(constraint[1])
    loose_args = _argument("unknown", "string", "not in the schema")
    assert _accepts(grammar, _tools_section(_call("weather", 1, loose_args)))
    assert _accepts(
        grammar,
        _tools_section(_call("weather", 1), _call("forecast", 2)),
    )
    assert not _accepts(grammar, _tools_section(_call("search", 1)))
    assert not _accepts(
        grammar,
        _tools_section(_call("weather", 1), _call("search", 2)),
    )
    assert _accepts(grammar, "No tool needed.") == (mode == "auto")
    assert all(not tool.function.strict for tool in tools)


@pytest.mark.parametrize("mode", ["auto", "required"])
@pytest.mark.parametrize("thinking_mode", [False, True])
def test_empty_allowed_tools_only_accepts_text(mode, thinking_mode):
    parser = FunctionCallParser(tools=[_tool()], tool_call_parser="kimi_k3")
    constraint = parser.get_structure_constraint(
        _allowed_choice(mode=mode, names=()), thinking_mode=thinking_mode
    )
    grammar = xgr.Grammar.from_structural_tag(constraint[1])
    prefix = "Thinking." + THINK_CLOSE if thinking_mode else ""
    assert _accepts(grammar, prefix + "No tool needed.")
    assert not _accepts(grammar, prefix + _tools_section(_valid_weather_call()))
    assert not _accepts(grammar, prefix + _valid_weather_call())


@pytest.mark.parametrize("mode", ["auto", "required"])
@pytest.mark.parametrize("parallel", [False, True])
def test_allowed_tools_token_matching_preserves_parallel_and_strict(mode, parallel):
    tools = [_tool(), _tool("search")]
    with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.OFF):
        constraint = FunctionCallParser(
            tools=tools, tool_call_parser="kimi_k3"
        ).get_structure_constraint(
            _allowed_choice(mode=mode), parallel_tool_calls=parallel, thinking_mode=True
        )
    tag = constraint[1]
    prefix = "Thinking." + THINK_CLOSE
    assert _token_accepts(tag, prefix + _tools_section(_valid_weather_call()))
    assert not _token_accepts(tag, prefix + _tools_section(_call("weather", 1)))
    assert (
        _token_accepts(
            tag, prefix + _tools_section(_valid_weather_call(), _valid_weather_call(2))
        )
        == parallel
    )
    matcher = xgr.GrammarMatcher(_TOKEN_COMPILER.compile_structural_tag(tag))
    assert matcher.accept_string(prefix + TOOLS_OPEN + '<|open|>call tool="')
    assert not matcher.accept_token(ord("s"))


def test_allowed_tools_honors_parameter_strict_level_without_mutating_declarations():
    tools = [_tool(strict=False)]
    with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.PARAMETER):
        constraint = FunctionCallParser(
            tools=tools, tool_call_parser="kimi_k3"
        ).get_structure_constraint(_allowed_choice())
    assert _token_accepts(constraint[1], _tools_section(_valid_weather_call()))
    assert not _token_accepts(constraint[1], _tools_section(_call("weather", 1)))
    assert not tools[0].function.strict


def test_allowed_tools_compile_failure_is_an_invalid_grammar_not_unconstrained():
    tool = _tool()
    tool.function.parameters = {
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/missing"}},
        "required": ["value"],
    }
    constraint = FunctionCallParser(
        tools=[tool], tool_call_parser="kimi_k3"
    ).get_structure_constraint(_allowed_choice())
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "Hello"}], tool_choice=_allowed_choice()
    )
    params = request.to_sampling_params([], {}, constraint)
    backend = XGrammarGrammarBackend(
        tokenizer=Mock(init_xgrammar=lambda: (_TOKENIZER_INFO, None)), vocab_size=257
    )
    try:
        result = backend.dispatch_structural_tag(params["structural_tag"])
        assert isinstance(result, InvalidGrammarObject)
        assert "missing" in result.error_message
    finally:
        backend.executor.shutdown(wait=True)


def test_function_call_parser_uses_native_tag_for_named_tool_choice():
    tool_choice = ToolChoice(function=ToolChoiceFuncName(name="forecast"))
    constraint = FunctionCallParser(
        [_tool(), _tool("forecast")], "kimi_k3"
    ).get_structure_constraint(tool_choice)
    assert constraint is not None
    grammar = xgr.Grammar.from_structural_tag(constraint[1])
    forecast_call = _call(
        "forecast",
        1,
        _argument("city", "string", "London"),
        _argument("days", "number", "2"),
    )

    assert _accepts(grammar, _tools_section(forecast_call))
    assert not _accepts(grammar, _tools_section(_valid_weather_call()))


def test_non_strict_tool_keeps_xtml_structure_and_loose_parameters():
    grammar = _grammar([_tool(strict=False)], tool_choice="required")
    call = _call(
        "weather",
        1,
        _argument("custom", "array", '["x",1]'),
        _argument("other", "string", "raw text"),
    )

    assert _accepts(grammar, _tools_section(call))
    assert not _accepts(grammar, _tools_section("unstructured"))


def test_strict_schema_supports_refs_and_mixed_unions():
    tool = Tool(
        type="function",
        function=Function(
            name="convert",
            strict=True,
            parameters={
                "type": "object",
                "$defs": {
                    "mode": {
                        "type": "string",
                        "enum": ["fast", "safe"],
                    }
                },
                "properties": {
                    "mode": {"$ref": "#/$defs/mode"},
                    "value": {
                        "anyOf": [
                            {"type": "string", "enum": ["auto"]},
                            {
                                "type": "integer",
                                "minimum": 2,
                                "maximum": 3,
                            },
                        ]
                    },
                },
                "required": ["mode", "value"],
                "additionalProperties": False,
            },
        ),
    )
    grammar = _grammar([tool], tool_choice="required")

    assert _accepts(
        grammar,
        _tools_section(
            _call(
                "convert",
                1,
                _argument("mode", "string", "fast"),
                _argument("value", "number", "2"),
            )
        ),
    )
    assert not _accepts(
        grammar,
        _tools_section(
            _call(
                "convert",
                1,
                _argument("mode", "string", "unsafe"),
                _argument("value", "number", "1"),
            )
        ),
    )


def _value_tool(value_schema, **extra):
    return Tool(
        type="function",
        function=Function(
            name="emit",
            strict=True,
            parameters={
                "type": "object",
                "required": ["value"],
                "additionalProperties": False,
                "properties": {"value": value_schema},
                **extra,
            },
        ),
    )


def _accepts_value(grammar, value):
    return _accepts(
        grammar,
        _tools_section(_call("emit", 1, _argument("value", "object", value))),
    )


def test_strict_schema_resolves_refs_into_the_root_structure():
    """Each argument compiles as its own schema, so refs into the root's
    properties (kvv TestReferences) must still resolve there."""
    sibling = _grammar(
        [
            _value_tool(
                {
                    "type": "object",
                    "properties": {
                        "a": {"type": "string"},
                        "b": {"$ref": "#/properties/value/properties/a"},
                    },
                }
            )
        ],
        tool_choice="required",
    )
    assert _accepts_value(sibling, '{"a":"x","b":"y"}')
    assert not _accepts_value(sibling, '{"b":1}')

    items = _grammar(
        [
            _value_tool(
                {
                    "type": "object",
                    "properties": {
                        "list": {"type": "array", "items": {"type": "string"}},
                        "one": {"$ref": "#/properties/value/properties/list/items"},
                    },
                }
            )
        ],
        tool_choice="required",
    )
    assert _accepts_value(items, '{"list":["a"],"one":"b"}')
    assert not _accepts_value(items, '{"one":2}')

    # A ref chain through both a definition pool and the root structure.
    chained = _grammar(
        [
            _value_tool(
                {
                    "type": "object",
                    "properties": {
                        "a": {"$ref": "#/$defs/S"},
                        "b": {"type": "integer"},
                        "c": {"$ref": "#/properties/value/properties/b"},
                    },
                },
                **{"$defs": {"S": {"type": "string"}}},
            )
        ],
        tool_choice="required",
    )
    assert _accepts_value(chained, '{"a":"s","b":1,"c":2}')
    assert not _accepts_value(chained, '{"c":"two"}')


def test_strict_schema_resolves_recursive_root_structure_refs():
    tree = {
        "type": "object",
        "properties": {
            "kids": {
                "type": "array",
                "items": {"$ref": "#/properties/value"},
            }
        },
        "additionalProperties": False,
    }
    grammar = _grammar([_value_tool(tree)], tool_choice="required")
    assert _accepts_value(grammar, '{"kids":[{"kids":[]},{}]}')
    assert not _accepts_value(grammar, '{"kids":[{"kids":[1]}]}')


def test_strict_schema_handles_number_enums_and_all_of_integer_constraints():
    tool = Tool(
        type="function",
        function=Function(
            name="score",
            strict=True,
            parameters={
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "enum": [1, 1.5],
                    },
                    "count": {
                        "allOf": [
                            {"type": "number"},
                            {"type": "integer", "minimum": 1},
                        ]
                    },
                },
                "required": ["value", "count"],
                "additionalProperties": False,
            },
        ),
    )
    grammar = _grammar([tool], tool_choice="required")

    assert _accepts(
        grammar,
        _tools_section(
            _call(
                "score",
                1,
                _argument("value", "number", "1"),
                _argument("count", "number", "2"),
            )
        ),
    )
    assert not _accepts(
        grammar,
        _tools_section(
            _call(
                "score",
                1,
                _argument("value", "number", "2"),
                _argument("count", "number", "1.5"),
            )
        ),
    )


def test_strict_schema_handles_one_sided_negative_integer_minimum():
    tool = Tool(
        type="function",
        function=Function(
            name="submit",
            strict=True,
            parameters={
                "type": "object",
                "properties": {
                    "value": {
                        "type": "integer",
                        "minimum": -1000000,
                    }
                },
                "required": ["value"],
                "additionalProperties": False,
            },
        ),
    )
    grammar = _grammar([tool], tool_choice="required")

    for value in ("-1000000", "-999999", "-1", "0", "1000001"):
        assert _accepts(
            grammar,
            _tools_section(_call("submit", 1, _argument("value", "number", value))),
        )
    for value in ("-", "-1000001", "1.5"):
        assert not _accepts(
            grammar,
            _tools_section(_call("submit", 1, _argument("value", "number", value))),
        )


def test_strict_schema_enforces_non_ascii_property_names():
    """An emoji or CJK property name (kvv TestEnforcerCases) keeps its object
    constraint; models emit such names as raw UTF-8."""
    key = "abc\U0001f60a"
    value_schema = {
        "type": "object",
        "properties": {key: {"type": "string"}},
        "required": [key],
        "additionalProperties": False,
    }
    grammar = _grammar([_value_tool(value_schema)], tool_choice="required")
    assert _accepts_value(grammar, json.dumps({key: "x"}, ensure_ascii=False))
    assert not _accepts_value(grammar, "{}")
    assert not _accepts_value(grammar, json.dumps({key: 1}, ensure_ascii=False))


def test_strict_root_admits_undeclared_arguments_only_when_declared_open():
    schema = {
        "type": "object",
        "properties": {"count": {"type": "number"}},
        "required": ["count"],
    }
    call = _kvv_call(
        _argument("count", "number", "1"), _argument("confidence", "number", "0.9")
    )

    assert not _accepts(_kvv_grammar(schema), call)
    assert _accepts(_kvv_grammar({**schema, "additionalProperties": True}), call)


def test_dynamic_argument_key_compiles_without_xgrammar_unicode_warning(capfd):
    tool = Tool(
        type="function",
        function=Function(
            name="annotate",
            strict=True,
            parameters={
                "type": "object",
                "properties": {},
            },
        ),
    )
    grammar = _grammar([tool], tool_choice="required")

    assert _accepts(
        grammar,
        _tools_section(_call("annotate", 1, _argument("置信度", "number", "0.9"))),
    )
    assert "Negative Character class" not in capfd.readouterr().err


def test_strict_empty_object_accepts_no_arguments_only():
    tool = Tool(
        type="function",
        function=Function(
            name="ping",
            strict=True,
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
    )
    grammar = _grammar([tool], tool_choice="required")

    assert _accepts(grammar, _tools_section(_call("ping", 1)))
    assert not _accepts(
        grammar,
        _tools_section(_call("ping", 1, _argument("unexpected", "string", "value"))),
    )


def test_tool_strict_level_controls_native_tag_parameter_schema():
    invalid_call = _tools_section(
        _call(
            "weather",
            264,
            _argument("city", "string", "paris"),
            _argument("days", "number", "99"),
        )
    )
    empty_call = _tools_section(_call("weather", 264))

    with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.OFF.value):
        constraint = FunctionCallParser(
            [_tool(strict=False)], "kimi_k3"
        ).get_structure_constraint("auto")
        assert constraint is not None
        assert _token_accepts(constraint[1], invalid_call)
        assert not _token_accepts(constraint[1], empty_call)

    with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.FUNCTION.value):
        constraint = FunctionCallParser(
            [_tool(strict=False)], "kimi_k3"
        ).get_structure_constraint("auto")
        assert constraint is not None
        grammar = xgr.Grammar.from_structural_tag(constraint[1])
        assert _accepts(grammar, invalid_call)
        assert _accepts(grammar, empty_call)

    with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.PARAMETER.value):
        constraint = FunctionCallParser(
            [_tool(strict=False)], "kimi_k3"
        ).get_structure_constraint("auto")
        assert constraint is not None
        assert not _accepts(
            xgr.Grammar.from_structural_tag(constraint[1]), invalid_call
        )


def test_auto_hook_constrains_all_calls_and_requires_nonempty_values():
    structural_tag = get_kimik3_auto_tool_call_structural_tag([_tool(strict=False)])
    assert structural_tag is not None
    first = _call(
        "weather",
        3,
        _argument("city", "string", "Paris"),
        _argument("days", "number", "3"),
    )
    second = _call(
        "weather",
        264,
        _argument("city", "string", "London"),
        _argument("days", "number", "2"),
    )

    assert _token_accepts(structural_tag, _tools_section(first, second))
    assert not _token_accepts(
        structural_tag,
        _tools_section(first, _call("weather", 264)),
    )
    assert not _token_accepts(
        structural_tag,
        _tools_section(
            _call(
                "weather",
                3,
                _argument("city", "string", ""),
                _argument("days", "number", "3"),
            )
        ),
    )
    assert not _token_accepts(structural_tag, _tools_section(_call("weather", 3)))


def test_auto_hook_rejects_unknown_or_unclosed_calls():
    structural_tag = get_kimik3_auto_tool_call_structural_tag([_tool(strict=False)])
    assert structural_tag is not None
    call = _call(
        "weather",
        49,
        _argument("city", "string", "Paris"),
        _argument("days", "number", "3"),
    )
    unknown = _call(
        "forecast",
        49,
        _argument("city", "string", "Paris"),
        _argument("days", "number", "3"),
    )

    assert not _token_accepts(structural_tag, _tools_section(unknown))
    assert not _token_accepts(
        structural_tag, TOOLS_OPEN + call.removesuffix(CALL_CLOSE)
    )
    assert not _token_accepts(structural_tag, TOOLS_OPEN + call)


def test_auto_hook_does_not_swallow_parser_visible_closes():
    structural_tag = get_kimik3_auto_tool_call_structural_tag([_tool(strict=False)])
    assert structural_tag is not None
    output = (
        TOOLS_OPEN
        + '<|open|>call tool="weather" index="23"<|sep|>'
        + _argument("city", "string", "Paris")
        + '<|open|>argument key="days" type="number"<|sep|>'
        + ARGUMENT_CLOSE
        + CALL_CLOSE
        + "3"
        + ARGUMENT_CLOSE
        + CALL_CLOSE
        + TOOLS_CLOSE
    )

    parsed = KimiK3Detector().detect_and_parse(output, [_tool(strict=False)])

    assert json.loads(parsed.calls[0].parameters) == {"city": "Paris", "days": ""}
    assert not _token_accepts(structural_tag, output)


@pytest.mark.parametrize(
    "tool_strict_level",
    [
        ToolStrictLevel.OFF,
        ToolStrictLevel.FUNCTION,
        ToolStrictLevel.PARAMETER,
    ],
)
def test_parallel_tool_calls_false_rejects_second_call(tool_strict_level):
    with envs.SGLANG_TOOL_STRICT_LEVEL.override(tool_strict_level.value):
        constraint = FunctionCallParser(
            [_tool(strict=False)], "kimi_k3"
        ).get_structure_constraint("auto", parallel_tool_calls=False)
    assert constraint is not None
    first = _call(
        "weather",
        165,
        _argument("city", "string", "Paris"),
        _argument("days", "number", "3"),
    )
    second = _call(
        "weather",
        166,
        _argument("city", "string", "London"),
        _argument("days", "number", "2"),
    )

    assert _token_accepts(constraint[1], _tools_section(first))
    assert not _token_accepts(constraint[1], _tools_section(first, second))
    assert not _token_accepts(
        constraint[1], _tools_section(first) + _tools_section(second)
    )


def test_parallel_tool_calls_true_constrains_every_call():
    grammar = _grammar(
        [_tool(strict=False)],
        parallel_tool_calls=True,
    )
    first = _call(
        "weather",
        7,
        _argument("city", "string", "Paris"),
    )
    second = _call(
        "weather",
        19,
        _argument("other", "array", '["loose"]'),
    )

    assert _accepts(grammar, _tools_section(first, second))


def test_parameter_level_constrains_every_parallel_call():
    with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.PARAMETER.value):
        constraint = FunctionCallParser(
            [_tool(strict=False)], "kimi_k3"
        ).get_structure_constraint("auto")
    assert constraint is not None
    grammar = xgr.Grammar.from_structural_tag(constraint[1])
    first = _valid_weather_call(index=3)
    valid_second = _call(
        "weather",
        49,
        _argument("city", "string", "London"),
        _argument("days", "number", "2"),
    )
    invalid_second = _call(
        "weather",
        49,
        _argument("city", "string", "london"),
        _argument("days", "number", "99"),
    )

    assert _accepts(grammar, _tools_section(first, valid_second))
    assert not _accepts(grammar, _tools_section(first, invalid_second))


def test_strict_tool_without_parameters_compiles_to_empty_arguments():
    """SGLANG_TOOL_STRICT_LEVEL=2 marks every tool strict, including tools
    that declare no parameters; the grammar build must not fail for them."""
    tool = Tool(type="function", function=Function(name="ping", strict=True))
    grammar = _grammar([tool], tool_choice="required")

    assert _accepts(grammar, _tools_section(_call("ping", 1)))
    assert not _accepts(
        grammar,
        _tools_section(_call("ping", 1, _argument("x", "string", "y"))),
    )


def test_parameter_level_keeps_constraint_with_no_parameter_tool():
    """A single no-parameter tool must not poison the whole request: a build
    error here was swallowed and required fell back to a JSON-only grammar
    the K3 parser cannot read."""
    tools = [
        _tool(strict=False),
        Tool(type="function", function=Function(name="ping")),
    ]
    with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.PARAMETER.value):
        constraint = FunctionCallParser(tools, "kimi_k3").get_structure_constraint(
            "required"
        )

    assert constraint is not None
    assert constraint[0] == "structural_tag"


def test_all_of_number_branches_do_not_narrow_to_integer():
    """allOf with only number branches was intersected down to integer,
    silently dropping non-integer enum values."""
    tool = Tool(
        type="function",
        function=Function(
            name="scale",
            strict=True,
            parameters={
                "type": "object",
                "properties": {
                    "factor": {"allOf": [{"type": "number"}], "enum": [1.5, 2]},
                },
                "required": ["factor"],
                "additionalProperties": False,
            },
        ),
    )
    grammar = _grammar([tool], tool_choice="required")

    assert _accepts(
        grammar,
        _tools_section(_call("scale", 1, _argument("factor", "number", "1.5"))),
    )
    assert not _accepts(
        grammar,
        _tools_section(_call("scale", 1, _argument("factor", "number", "3"))),
    )


def test_auto_hook_serializes_into_sampling_parameters():
    constraint = FunctionCallParser(
        [_tool(strict=False)], "kimi_k3"
    ).get_structure_constraint("auto")
    assert constraint is not None
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "Weather?"}],
        max_completion_tokens=16,
    )

    sampling_params = request.to_sampling_params(
        stop=[],
        model_generation_config={},
        tool_call_constraint=constraint,
    )

    serialized = json.loads(sampling_params["structural_tag"])
    assert serialized["type"] == "structural_tag"
    assert serialized["format"]["type"] == "triggered_tags"


def test_auto_hook_forces_one_typed_property_when_none_are_required():
    tool = Tool(
        type="function",
        function=Function(
            name="search",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
            },
        ),
    )
    structural_tag = get_kimik3_auto_tool_call_structural_tag([tool])
    assert structural_tag is not None

    assert _token_accepts(
        structural_tag,
        _tools_section(_call("search", 1, _argument("limit", "number", "3"))),
    )
    assert not _token_accepts(structural_tag, _tools_section(_call("search", 1)))


def test_auto_hook_keeps_structure_for_ambiguous_required_argument_type():
    tool = Tool(
        type="function",
        function=Function(
            name="lookup",
            parameters={
                "type": "object",
                "properties": {
                    "key": {"type": ["string", "integer"]},
                },
                "required": ["key"],
            },
        ),
    )

    structural_tag = get_kimik3_auto_tool_call_structural_tag([tool])
    assert structural_tag is not None
    grammar = xgr.Grammar.from_structural_tag(structural_tag)

    assert _accepts(
        grammar,
        _tools_section(_call("lookup", 9254, _argument("key", "number", "3"))),
    )
    assert not _accepts(
        grammar,
        TOOLS_OPEN + _call("lookup", 9254, _argument("key", "number", "3")),
    )


def test_parameter_level_applies_to_other_model_native_tags():
    with envs.SGLANG_TOOL_STRICT_LEVEL.override(ToolStrictLevel.PARAMETER.value):
        constraint = FunctionCallParser(
            [_tool(strict=False)], "kimi_k2"
        ).get_structure_constraint("auto")

    assert constraint is not None
    serialized = constraint[1].model_dump_json()
    assert '"properties"' in serialized
    assert '"city"' in serialized


def test_reasoning_prefix_is_owned_by_exactly_one_layer():
    tool = _tool()
    wrapped_by_xgrammar = _grammar([tool], tool_choice="required", thinking_mode=True)
    post_reasoning_only = _grammar([tool], tool_choice="required", thinking_mode=False)
    output = "reasoning" + THINK_CLOSE + _tools_section(_valid_weather_call())

    assert _accepts(wrapped_by_xgrammar, output)
    assert not _accepts(post_reasoning_only, output)
    assert _accepts(post_reasoning_only, _tools_section(_valid_weather_call()))


def test_output_may_start_inside_the_prefilled_response():
    # Without thinking the prompt ends with the response open marker.
    call = _tools_section(_valid_weather_call())
    required = _grammar([_tool()], tool_choice="required")
    assert _accepts(
        required, "Hi there!<|close|>response<|sep|>" + call + MESSAGE_CLOSE
    )
    assert not _accepts(required, "Hi there!<|close|>response<|sep|>" + MESSAGE_CLOSE)
    assert not _accepts(
        required, "Hi<|close|>response<|sep|>" + MESSAGE_CLOSE + call + MESSAGE_CLOSE
    )

    none = _grammar([_tool()], tool_choice="none")
    assert _accepts(none, "Sunny.<|close|>response<|sep|>" + MESSAGE_CLOSE)
    assert not _accepts(none, "<|close|>response<|sep|>" + MESSAGE_CLOSE)
    assert not _accepts(none, "Sunny.<|close|>response<|sep|>" + call)


def test_tool_choice_none_lets_a_continued_answer_go_on_or_end():
    """A partial answer already fills the open response channel, so its
    continuation may start with whitespace or close at once; tools stay out."""
    grammar = _grammar([_tool()], tool_choice="none", answer_prefilled=True)
    call = _tools_section(_valid_weather_call())

    assert _accepts(grammar, " 3, 4" + RESPONSE_CLOSE + MESSAGE_CLOSE)
    assert _accepts(grammar, RESPONSE_CLOSE + MESSAGE_CLOSE)
    assert not _accepts(grammar, " 3" + RESPONSE_CLOSE + call)
    assert not _accepts(grammar, call + MESSAGE_CLOSE)


def test_single_call_auto_admits_the_turn_close():
    grammar = _grammar([_tool()], parallel_tool_calls=False)
    assert _accepts(grammar, _tools_section(_valid_weather_call()) + MESSAGE_CLOSE)


# Strict schemas below come from the Kimi Vendor Verifier's walle cases.
_N_REQUIRED_SELF = {
    "type": "object",
    "properties": {"next": {"$ref": "#/$defs/N"}},
    "required": ["next"],
}


def _kvv_tool(parameters):
    return Tool(
        type="function",
        function=Function(name="kvv", strict=True, parameters=parameters),
    )


def _resolve(parameters):
    if not walle_installed():
        pytest.skip("walle is not installed")
    return run_on_tool_schema_loop(
        resolve_kimi_k3_tool_schemas(tools=[_kvv_tool(parameters)])
    )


def _kvv_grammar(parameters):
    canonical, rejection = _resolve(parameters)
    assert rejection is None, rejection
    return _grammar([_kvv_tool(canonical[0])], tool_choice="required")


def _kvv_call(*arguments):
    return _tools_section(_call("kvv", 1, *arguments))


@pytest.mark.parametrize(
    "schema",
    [
        {
            "type": "object",
            "properties": {"node": {"$ref": "#/$defs/N"}},
            "$defs": {"N": _N_REQUIRED_SELF},
        },
        {
            "type": "object",
            "properties": {"root": {"$ref": "#/$defs/A"}},
            "required": ["root"],
            "$defs": {
                "A": {
                    "type": "object",
                    "properties": {"b": {"$ref": "#/$defs/B"}},
                    "required": ["b"],
                },
                "B": {
                    "type": "object",
                    "properties": {"a": {"$ref": "#/$defs/A"}},
                    "required": ["a"],
                },
            },
        },
        {
            "type": "object",
            "properties": {"root": {"$ref": "#/$defs/L1"}},
            "required": ["root"],
            "$defs": {
                "L1": {
                    "type": "object",
                    "properties": {"level2": {"$ref": "#/$defs/L2"}},
                    "required": ["level2"],
                },
                "L2": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/L1"}},
            },
        },
    ],
)
def test_strict_schema_without_finite_instance_is_rejected(schema):
    """walle rejects these; XGrammar compiles them and a forced call can only run
    to max_tokens."""
    _, rejection = _resolve(schema)
    assert "tools.function.parameters is not a valid" in rejection


@pytest.mark.parametrize(
    "schema",
    [
        {
            "type": "object",
            "properties": {"node": {"$ref": "#/$defs/N"}},
            "$defs": {
                "N": {
                    "type": "object",
                    "properties": {"next": {"$ref": "#/$defs/N"}},
                }
            },
        },
        {
            "type": "object",
            "properties": {"root": {"$ref": "#/$defs/L1"}},
            "required": ["root"],
            "$defs": {
                "L1": {
                    "type": "object",
                    "properties": {"level2": {"$ref": "#/$defs/L2"}},
                    "required": ["level2"],
                },
                "L2": {"type": "array", "items": {"$ref": "#/$defs/L1"}},
            },
        },
    ],
)
def test_strict_schema_with_finite_instance_is_accepted(schema):
    _, rejection = _resolve(schema)
    assert rejection is None


class TestWalleLiteValidation(CustomTestCase):
    def test_ref_under_unsupported_not_keyword_is_rejected(self):
        """Walle lite rejects $ref inside unsupported 'not' before canonicalization."""
        schema = {
            "type": "object",
            "properties": {"a": {"not": {"$ref": "#/$defs/N"}}},
            "$defs": {"N": _N_REQUIRED_SELF},
        }
        _, rejection = _resolve(schema)
        self.assertIn("$ref is not allowed", rejection)


def test_required_names_without_a_schema_keep_the_call_constrained():
    """Walle prunes required names that have no schema; they must not leave the
    call unconstrained."""
    grammar = _kvv_grammar(
        {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a", "b"],
        }
    )
    assert _accepts(grammar, _kvv_call(_argument("a", "string", "x")))
    assert not _accepts(grammar, _kvv_call())


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "string", "minLength": 10, "maxLength": 2},
        {"type": "integer", "minimum": 10, "maximum": 2},
        {"type": "array", "minItems": 10, "maxItems": 2, "items": {"type": "string"}},
    ],
)
def test_contradicting_bounds_compile_as_unconstrained(schema):
    """Walle degrades min > max to {}, which XGrammar would refuse to compile."""
    grammar = _kvv_grammar({"type": "object", "properties": {"a": schema}})
    assert _accepts(grammar, _kvv_call(_argument("a", "string", "x")))


def test_enum_without_a_value_of_its_type_keeps_the_type():
    grammar = _kvv_grammar(
        {"type": "object", "properties": {"v": {"type": ["null"], "enum": [False]}}}
    )
    assert _accepts(grammar, _kvv_call(_argument("v", "null", "null")))
    assert not _accepts(grammar, _kvv_call(_argument("v", "boolean", "false")))


def test_declared_keys_do_not_escape_through_additional_properties():
    grammar = _kvv_grammar(
        {
            "type": "object",
            "properties": {"a": {"type": "string"}, "abc": {"type": "integer"}},
            "additionalProperties": True,
        }
    )
    assert not _accepts(grammar, _kvv_call(_argument("a", "number", "1")))
    assert not _accepts(grammar, _kvv_call(_argument("abc", "string", "x")))
    for undeclared in ("ab", "abcd", "b"):
        assert _accepts(grammar, _kvv_call(_argument(undeclared, "number", "1")))


def test_single_anyof_branch_keeps_the_stricter_parent_bound():
    grammar = _kvv_grammar(
        {
            "type": "object",
            "properties": {
                "v": {"minLength": 20, "anyOf": [{"type": "string", "minLength": 10}]}
            },
        }
    )
    assert not _accepts(grammar, _kvv_call(_argument("v", "string", "a" * 19)))
    assert _accepts(grammar, _kvv_call(_argument("v", "string", "a" * 20)))


def test_walle_degrades_a_contradicting_single_anyof_branch_to_any_value():
    # walle degrades the merged branch (minLength 20 > maxLength 15) to {}.
    grammar = _kvv_grammar(
        {
            "type": "object",
            "properties": {
                "v": {
                    "minLength": 20,
                    "anyOf": [{"type": "string", "minLength": 10, "maxLength": 15}],
                }
            },
        }
    )
    for length in (1, 30):
        assert _accepts(grammar, _kvv_call(_argument("v", "string", "a" * length)))
    assert _accepts(grammar, _kvv_call(_argument("v", "number", "1")))


def test_auto_hook_constrains_required_optional_and_ambiguous_container_arguments():
    """Auto tool-call grammar constrains object/array values to valid JSON across all paths."""
    mcp_tool = Tool(
        type="function",
        function=Function(
            name="CallMcpTool",
            parameters={
                "type": "object",
                "properties": {
                    "server": {"type": "string"},
                    "arguments": {"type": "object"},
                    "todos": {"type": "array"},
                    'a"&b': {"type": "string"},
                },
                "required": ["server", "arguments"],
            },
        ),
    )
    ambiguous_tool = Tool(
        type="function",
        function=Function(
            name="ask_user",
            parameters={
                "type": "object",
                "properties": {
                    "questions": {"type": ["string", "array"]},
                },
                "required": ["questions"],
            },
        ),
    )
    structural_tag = get_kimik3_auto_tool_call_structural_tag(
        [mcp_tool, ambiguous_tool]
    )
    assert structural_tag is not None

    assert _token_accepts(
        structural_tag,
        _tools_section(
            _call(
                "CallMcpTool",
                1,
                _argument("server", "string", "user-nocode"),
                _argument(
                    "arguments",
                    "object",
                    '{"path":"index.html","html":"<html>a < b <|open|> <|close|x></html>","nested":[1,2]}',
                ),
                _argument("todos", "array", '[{"content":"ship it","done":false}]'),
                _argument("a&quot;&amp;b", "string", "raw & text"),
            )
        ),
    )
    assert _token_accepts(
        structural_tag,
        _tools_section(
            _call("ask_user", 2, _argument("questions", "array", '[{"header":"Q"}]'))
        ),
    )

    for bad_obj in (
        '{"content":"Fix "bug""}',
        '{"options": "" as any}',
        '{"a":1,}',
        '{"a":1',
        "",
    ):
        assert not _token_accepts(
            structural_tag,
            _tools_section(
                _call(
                    "CallMcpTool",
                    1,
                    _argument("server", "string", "user-nocode"),
                    _argument("arguments", "object", bad_obj),
                )
            ),
        )

    for bad_array in (
        '[{"content":"Fix "bug""}]',
        '[{"header":"Q","options": "" as any}]',
        "[1,2,]",
        "[1,2",
    ):
        assert not _token_accepts(
            structural_tag,
            _tools_section(
                _call(
                    "CallMcpTool",
                    1,
                    _argument("server", "string", "user-nocode"),
                    _argument("arguments", "object", "{}"),
                    _argument("todos", "array", bad_array),
                )
            ),
        )
        assert not _token_accepts(
            structural_tag,
            _tools_section(
                _call("ask_user", 2, _argument("questions", "array", bad_array))
            ),
        )


def test_auto_hook_caps_container_json_whitespace_and_respects_server_config():
    """Structural whitespace in auto container JSON is bounded while string contents stay unbounded."""
    tool = Tool(
        type="function",
        function=Function(
            name="emit",
            parameters={
                "type": "object",
                "properties": {"payload": {"type": "object"}},
                "required": ["payload"],
            },
        ),
    )

    default_tag = get_kimik3_auto_tool_call_structural_tag([tool])
    assert default_tag is not None
    assert _token_accepts(
        default_tag,
        _tools_section(
            _call("emit", 1, _argument("payload", "object", '{"a":""' + " " * 16 + "}"))
        ),
    )
    assert not _token_accepts(
        default_tag,
        _tools_section(
            _call("emit", 1, _argument("payload", "object", '{"a":""' + " " * 17 + "}"))
        ),
    )
    assert _token_accepts(
        default_tag,
        _tools_section(
            _call(
                "emit", 1, _argument("payload", "object", '{"a":"' + " " * 128 + '"}')
            )
        ),
    )

    class _ServingStub:
        constrained_json_max_whitespace_cnt = 4

    with patch(
        "sglang.srt.function_call.kimik3_structural_tag.get_serving",
        return_value=_ServingStub(),
    ):
        configured_tag = get_kimik3_auto_tool_call_structural_tag([tool])
    assert configured_tag is not None
    assert _token_accepts(
        configured_tag,
        _tools_section(
            _call("emit", 1, _argument("payload", "object", '{"a":""' + " " * 4 + "}"))
        ),
    )
    assert not _token_accepts(
        configured_tag,
        _tools_section(
            _call("emit", 1, _argument("payload", "object", '{"a":""' + " " * 5 + "}"))
        ),
    )


def _matcher_at_string_value_start(value_schema):
    grammar = _grammar([_value_tool(value_schema)], tool_choice="required")
    call = _tools_section(_call("emit", 1, _argument("value", "string", "")))
    matcher = xgr.GrammarMatcher(_TOKEN_COMPILER.compile_grammar(grammar))
    for token_id in call[: call.index(ARGUMENT_CLOSE)].encode():
        assert matcher.accept_token(token_id)
    return matcher


def _close_token_allowed(matcher):
    bitmask = xgr.allocate_token_bitmask(1, _TOKENIZER_INFO.vocab_size)
    matcher.fill_next_token_bitmask(bitmask)
    word = int(bitmask[0, _CLOSE_TOKEN_ID // 32])
    return bool((word >> (_CLOSE_TOKEN_ID % 32)) & 1)


def _close_text_allowed(value_schema, prefix):
    matcher = _matcher_at_string_value_start(value_schema)
    return all(
        matcher.accept_token(token_id) for token_id in (prefix + _CLOSE_TOKEN).encode()
    )


@pytest.mark.parametrize(
    "min_length, value_schema",
    [
        (
            1,
            {
                "type": "string",
                "minLength": 1,
                "description": "Shell command",
                "title": "Command",
                "default": "ls",
                "examples": ["ls"],
                "$comment": "",
                "deprecated": False,
                "readOnly": False,
                "writeOnly": False,
                "$defs": {},
                "definitions": {},
            },
        ),
        (40, {"type": "string", "minLength": 40}),
        (20, {"minLength": 20, "anyOf": [{"type": "string", "minLength": 10}]}),
        (20, {"type": "string", "minLength": 20, "maxLength": 25}),
    ],
)
def test_string_min_length_masks_close_until_reached(min_length, value_schema):
    """<|close|> before minLength lets the model emit <|close|>tools<|sep|>,
    the server stop string, and end the call with a too-short value."""
    matcher = _matcher_at_string_value_start(value_schema)
    for length in range(min_length + 1):
        allowed = length == min_length
        assert _close_token_allowed(matcher) is allowed, length
        assert (
            _close_text_allowed(value_schema=value_schema, prefix="a" * length)
            is allowed
        ), length
        if length < min_length:
            assert matcher.accept_token(ord("a"))
    # minLength counts characters, not UTF-8 bytes;
    # prefix/seam only block "<|" (or "<" when minLength > 32).
    for char in ("é", "中", "\n"):
        for length, allowed in ((min_length - 1, False), (min_length, True)):
            prefix = char * length
            matcher = _matcher_at_string_value_start(value_schema)
            assert all(matcher.accept_token(token_id) for token_id in prefix.encode())
            assert _close_token_allowed(matcher) is allowed
            assert (
                _close_text_allowed(value_schema=value_schema, prefix=prefix) is allowed
            )


def _accepts_string_value(value_schema, value):
    grammar = _grammar([_value_tool(value_schema)], tool_choice="required")
    call = _call("emit", 1, _argument("value", "string", value))
    return _accepts(grammar, _tools_section(call))


@pytest.mark.parametrize(
    "value_schema",
    [
        {"type": "string"},
        {"type": ["string", "null"]},
        {"type": "string", "minLength": 2},
        {"type": "string", "minLength": 2, "maxLength": 40},
    ],
)
def test_string_value_excludes_close_text_but_admits_angle_brackets(value_schema):
    for close_text in (TOOLS_CLOSE, f"{_CLOSE_TOKEN}x"):
        assert not _accepts_string_value(value_schema, f"ab{close_text}")
    assert _accepts_string_value(value_schema, "ab < c <div> </parameter> <|>")
    assert _accepts_string_value(value_schema, "<div>")
    assert _accepts_string_value(value_schema, "<!DOCTYPE html>")
    assert _accepts_string_value(value_schema, "a < b")


def test_string_min_length_dfa_admits_lt_and_guards_seam():
    """For minLength <= 32, '<' is allowed in the prefix and across the seam,
    blocking only '<|' rather than later '|close|>' sequences."""
    for schema in (
        {"type": "string", "minLength": 1},
        {"type": "string", "minLength": 1, "maxLength": 1},
    ):
        assert _accepts_string_value(schema, "<")
        assert _accepts_string_value(schema, "中")
        assert _accepts_string_value(schema, "é")
        assert not _accepts_string_value(schema, _CLOSE_TOKEN)

    for schema in (
        {"type": "string", "minLength": 1},
        {"type": "string", "minLength": 1, "maxLength": 10},
    ):
        assert _accepts_string_value(schema, "<x|close|>")
        assert not _accepts_string_value(schema, "<|a")

    bounded_seam = {"type": "string", "minLength": 1, "maxLength": 3}
    assert _accepts_string_value(bounded_seam, "<ab")
    assert _accepts_string_value(bounded_seam, "<<<")
    assert not _accepts_string_value(bounded_seam, "<abc")
    assert not _accepts_string_value(bounded_seam, "<<<<")
    assert not _accepts_string_value(bounded_seam, "<|a")

    exact_two = {"type": "string", "minLength": 2, "maxLength": 2}
    assert _accepts_string_value(exact_two, "a<")
    assert not _accepts_string_value(exact_two, "<|")
    assert not _accepts_string_value(exact_two, "a")
    assert not _accepts_string_value(exact_two, "abc")

    for schema in (
        {"type": "string", "minLength": 5},
        {"type": "string", "minLength": 5, "maxLength": 20},
    ):
        assert _accepts_string_value(schema, "12345<|>")
        assert _accepts_string_value(schema, "abcd<")
        assert _accepts_string_value(schema, "abcd<x|close|>")
        assert not _accepts_string_value(schema, "123<|>")
        assert not _accepts_string_value(schema, "abcd<|close|>")
        assert not _accepts_string_value(schema, "abc<<|close|>")
        assert not _accepts_string_value(schema, "abcde<|close|>")

    # minLength > 32 falls back to the [^<] prefix path.
    over_threshold = {"type": "string", "minLength": 33}
    assert not _accepts_string_value(over_threshold, "<" + "a" * 32)
    assert _accepts_string_value(over_threshold, "a" * 33 + "<div>")

    exact_over_threshold = {"type": "string", "minLength": 33, "maxLength": 33}
    assert _accepts_string_value(exact_over_threshold, "a" * 33)
    assert not _accepts_string_value(exact_over_threshold, "a" * 32)
    assert not _accepts_string_value(exact_over_threshold, "a" * 34)
    assert not _accepts_string_value(exact_over_threshold, "<" + "a" * 32)


def test_multi_param_length_bounded_strings_compile_without_rule_collisions():
    tool = Tool(
        type="function",
        function=Function(
            name="emit",
            strict=True,
            parameters={
                "type": "object",
                "properties": {
                    "a": {"type": "string", "minLength": 2, "maxLength": 20},
                    "b": {"type": "string", "minLength": 3},
                    "c": {"type": "string", "minLength": 2, "maxLength": 2},
                },
                "required": ["a", "b", "c"],
                "additionalProperties": False,
            },
        ),
    )
    grammar = _grammar([tool], tool_choice="required")
    call = _call(
        "emit",
        1,
        _argument("a", "string", "a<"),
        _argument("b", "string", "<div>"),
        _argument("c", "string", "x<"),
    )
    assert _accepts(grammar, _tools_section(call))
    bad_call = _call(
        "emit",
        1,
        _argument("a", "string", "a<|close|>"),
        _argument("b", "string", "<div>"),
        _argument("c", "string", "x<"),
    )
    assert not _accepts(grammar, _tools_section(bad_call))


@pytest.mark.parametrize(
    "value_schema, argument_type, accepted, rejected",
    [
        ({"type": "string", "format": "date"}, "string", "2026-12-02", "soon"),
        ({"type": "string", "const": "ls"}, "string", "ls", "pwd"),
        ({"type": "integer"}, "number", "3", "three"),
    ],
)
def test_close_free_path_keeps_other_keywords_and_types(
    value_schema, argument_type, accepted, rejected
):
    grammar = _grammar([_value_tool(value_schema)], tool_choice="required")
    for value, expected in ((accepted, True), (rejected, False)):
        call = _call("emit", 1, _argument("value", argument_type, value))
        assert _accepts(grammar, _tools_section(call)) is expected, value


@pytest.mark.parametrize(
    "value_schema",
    [
        {"type": "string", "maxLength": 5},
        {"type": "string", "minLength": 2, "maxLength": 5},
    ],
)
def test_string_max_length_bounds_the_value(value_schema):
    for char in ("a", "é"):
        assert _accepts_string_value(value_schema, char * 5)
        assert not _accepts_string_value(value_schema, char * 6)


def test_string_non_int_and_inverted_length_bounds_fall_back_to_json_schema():
    """Non-integer or contradictory length bounds fall through to JSONSchemaFormat,
    so they behave as on base (inverted bounds still fail to compile)."""
    float_min = {"type": "string", "minLength": 20.0}
    assert _accepts_string_value(float_min, "a" * 20)
    assert not _accepts_string_value(float_min, "a" * 19)

    with pytest.raises(RuntimeError):
        _grammar(
            [_value_tool({"type": "string", "minLength": 10, "maxLength": 5})],
            tool_choice="required",
        )


def test_string_length_workaround_warnings_logged(caplog):
    with caplog.at_level(
        logging.WARNING,
        logger="sglang.srt.function_call.kimik3_structural_tag",
    ):
        _grammar(
            [_value_tool({"type": "string", "minLength": 1})],
            tool_choice="required",
        )
        assert caplog.messages == []

        _grammar(
            [_value_tool({"type": "string", "maxLength": 10})],
            tool_choice="required",
        )
        _grammar(
            [_value_tool({"type": "string", "minLength": 2, "maxLength": 20})],
            tool_choice="required",
        )
        assert len(caplog.messages) == 2
        assert "max_chars" in caplog.messages[0]
        assert "min_length=0, max_length=10" in caplog.messages[0]
        assert "max_chars" in caplog.messages[1]
        assert "min_length=2, max_length=20" in caplog.messages[1]

        caplog.clear()
        _grammar(
            [_value_tool({"type": "string", "minLength": 33})],
            tool_choice="required",
        )
        assert len(caplog.messages) == 1
        assert "min_length=33" in caplog.messages[0]
        assert "threshold (32)" in caplog.messages[0]
        assert "max_chars" not in caplog.messages[0]

        caplog.clear()
        _grammar(
            [_value_tool({"type": "string", "minLength": 40, "maxLength": 50})],
            tool_choice="required",
        )
        assert len(caplog.messages) == 2
        assert "max_chars" in caplog.messages[0]
        assert "min_length=40, max_length=50" in caplog.messages[0]
        assert "min_length=40" in caplog.messages[1]
        assert "threshold (32)" in caplog.messages[1]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
