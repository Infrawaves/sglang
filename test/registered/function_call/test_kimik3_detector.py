import json
import sys

import pytest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.kimik3_detector import KimiK3Detector
from sglang.srt.function_call.kimik3_format import (
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _make_tool(name: str) -> Tool:
    return Tool(
        type="function",
        function=Function(
            name=name,
            description=f"{name} tool",
            parameters={
                "type": "object",
                "properties": {"code": {"type": "string"}},
            },
        ),
    )


def _call_block(tool: str, index: int, args: dict[str, tuple[str, str]]) -> str:
    parts = [f'<|open|>call tool="{tool}" index="{index}"<|sep|>']
    for key, (arg_type, value) in args.items():
        parts.append(
            f'<|open|>argument key="{key}" type="{arg_type}"<|sep|>'
            f"{value}<|close|>argument<|sep|>"
        )
    parts.append("<|close|>call<|sep|>")
    return "".join(parts)


def _chunks(text: str, size: int) -> list[str]:
    return [text[index : index + size] for index in range(0, len(text), size)]


def _stream(
    detector: KimiK3Detector, chunks: list[str], tools: list[Tool]
) -> tuple[str, list[ToolCallItem]]:
    text = ""
    calls = []
    for chunk in chunks:
        result = detector.parse_streaming_increment(chunk, tools)
        text += result.normal_text
        calls.extend(result.calls)
    return text, calls


def test_detect_and_parse_single_call() -> None:
    detector = KimiK3Detector()
    tools = [_make_tool("python")]
    text = (
        f"{RESPONSE_OPEN}Let me run it.{RESPONSE_CLOSE}{TOOLS_OPEN}"
        + _call_block(
            "python",
            1,
            {"code": ("string", "print(1)"), "opts": ("object", '{"a": 1}')},
        )
        + TOOLS_CLOSE
    )
    result = detector.detect_and_parse(text, tools)
    assert result.normal_text == "Let me run it."
    assert len(result.calls) == 1
    assert result.calls[0].name == "python"
    assert json.loads(result.calls[0].parameters) == {
        "code": "print(1)",
        "opts": {"a": 1},
    }


def test_detect_and_parse_no_tools_channel() -> None:
    detector = KimiK3Detector()
    result = detector.detect_and_parse(
        f"{RESPONSE_OPEN}hi there{RESPONSE_CLOSE}{MESSAGE_CLOSE}",
        [_make_tool("python")],
    )
    assert result.normal_text == "hi there"
    assert result.calls == []


def test_detect_and_parse_multiple_calls() -> None:
    detector = KimiK3Detector()
    text = (
        TOOLS_OPEN
        + _call_block("python", 1, {"code": ("string", "a")})
        + _call_block("python", 2, {"code": ("string", "b")})
        + TOOLS_CLOSE
    )
    result = detector.detect_and_parse(text, [_make_tool("python")])
    assert [call.tool_index for call in result.calls] == [0, 1]
    assert json.loads(result.calls[1].parameters) == {"code": "b"}


def test_detect_and_parse_unclosed_tools_section() -> None:
    detector = KimiK3Detector()
    text = TOOLS_OPEN + _call_block("python", 1, {"code": ("string", "x")})
    result = detector.detect_and_parse(text, [_make_tool("python")])
    assert len(result.calls) == 1
    assert json.loads(result.calls[0].parameters) == {"code": "x"}


def test_attr_unescaping_and_raw_string_args() -> None:
    detector = KimiK3Detector()
    text = (
        f"{TOOLS_OPEN}"
        '<|open|>call tool="a&amp;b" index="1"<|sep|>'
        '<|open|>argument key="q" type="string"<|sep|>'
        "say &quot;hi&quot;<|close|>argument<|sep|>"
        "<|close|>call<|sep|>"
        f"{TOOLS_CLOSE}"
    )
    result = detector.detect_and_parse(text, [_make_tool("python")])
    assert result.calls[0].name == "a&b"
    assert json.loads(result.calls[0].parameters) == {"q": "say &quot;hi&quot;"}


def test_non_string_arg_json_decoding() -> None:
    detector = KimiK3Detector()
    text = (
        TOOLS_OPEN
        + _call_block(
            "python",
            1,
            {
                "n": ("number", "42"),
                "flag": ("boolean", "true"),
                "bad": ("object", "{not json"),
            },
        )
        + TOOLS_CLOSE
    )
    result = detector.detect_and_parse(text, [_make_tool("python")])
    assert json.loads(result.calls[0].parameters) == {
        "n": 42,
        "flag": True,
        "bad": "{not json",
    }


@pytest.mark.parametrize("chunk_size", [1, 7, 23])
def test_streaming_split_markers(chunk_size: int) -> None:
    detector = KimiK3Detector()
    tools = [_make_tool("python")]
    text = (
        f"{RESPONSE_OPEN}Hello!{RESPONSE_CLOSE}{TOOLS_OPEN}"
        + _call_block("python", 1, {"code": ("string", "print(2)")})
        + TOOLS_CLOSE
    )
    normal_text, calls = _stream(detector, _chunks(text, chunk_size), tools)
    assert normal_text == "Hello!"
    assert [c.name for c in calls if c.name] == ["python"]
    assert json.loads("".join(c.parameters for c in calls)) == {"code": "print(2)"}


def test_streaming_two_calls() -> None:
    detector = KimiK3Detector()
    tools = [_make_tool("python")]
    text = (
        TOOLS_OPEN
        + _call_block("python", 1, {"code": ("string", "a")})
        + _call_block("python", 2, {"code": ("string", "b")})
        + TOOLS_CLOSE
    )
    _, calls = _stream(detector, _chunks(text, 7), tools)
    assert [call.tool_index for call in calls if call.name] == [0, 1]
    assert [
        json.loads("".join(c.parameters for c in calls if c.tool_index == i))
        for i in (0, 1)
    ] == [
        {"code": "a"},
        {"code": "b"},
    ]


def test_streaming_plain_text_only() -> None:
    detector = KimiK3Detector()
    text, calls = _stream(
        detector, ["just a ", "plain ", "reply"], [_make_tool("python")]
    )
    assert text == "just a plain reply"
    assert calls == []


def test_streaming_bookkeeping_for_serving_layer() -> None:
    detector = KimiK3Detector()
    tools = [_make_tool("python")]
    text = (
        TOOLS_OPEN + _call_block("python", 1, {"code": ("string", "a")}) + TOOLS_CLOSE
    )
    _stream(detector, _chunks(text, 9), tools)
    assert detector.current_tool_id == 0
    assert detector.prev_tool_call_arr[0] == {
        "name": "python",
        "arguments": {"code": "a"},
    }
    assert json.loads(detector.streamed_args_for_tool[0]) == {"code": "a"}


def test_stream_end_reports_truncated_tools_section(caplog) -> None:
    """A tools section cut off before its closing tag used to vanish at
    end-of-stream: no call, no text, no log. It must at least be reported."""
    detector = KimiK3Detector()
    tools = [_make_tool("python")]
    truncated = TOOLS_OPEN + '<|open|>call tool="python" index="1"<|sep|>'
    text, calls = _stream(detector, _chunks(truncated, 7), tools)
    assert [c.name for c in calls] == ["python"]
    assert detector.incomplete_tool_call_indices == {0}
    with caplog.at_level("WARNING", logger="sglang.srt.function_call.kimik3_detector"):
        result = detector.finish(tools)
    assert result.calls == []
    assert TOOLS_OPEN not in (result.normal_text or "")
    assert "no complete tool call" in caplog.text


def test_stream_end_releases_held_back_text() -> None:
    detector = KimiK3Detector()
    tools = [_make_tool("python")]
    text, _ = _stream(detector, ["all done", "<"], tools)
    assert text == "all done"
    result = detector.finish(tools)
    assert text + (result.normal_text or "") == "all done<"


def test_stream_end_drops_truncated_marker() -> None:
    detector = KimiK3Detector()
    tools = [_make_tool("python")]
    text, _ = _stream(detector, ["all done", "<|open|>"], tools)
    result = detector.finish(tools)
    assert text + (result.normal_text or "") == "all done"


def test_detector_capabilities_and_registration() -> None:
    detector = KimiK3Detector()
    assert detector.supports_structural_tag()
    assert not detector.parses_required_natively()
    parser = FunctionCallParser([_make_tool("python")], "kimi_k3")
    assert isinstance(parser.detector, KimiK3Detector)
    assert parser.get_structure_constraint("required") is not None


@pytest.mark.parametrize("size", [1, 7, 23, 4096])
def test_streamed_arguments_match_non_streaming(size):
    args = {
        'a"&b': ("string", '中文 "quote" \\ path\n' * 100),
        "empty": ("string", ""),
        "obj": ("object", '{"a": [1, true, null]}'),
        "bad": ("number", "not JSON"),
    }
    # Escape the attribute independently of the raw string value.
    text = (
        TOOLS_OPEN
        + _call_block("python", 1, args).replace('key="a"&b"', 'key="a&quot;&amp;b"')
        + _call_block("python", 2, {})
        + TOOLS_CLOSE
    )
    detector = KimiK3Detector()
    _, calls = _stream(detector, _chunks(text, size), [_make_tool("python")])
    expected = detector.detect_and_parse(text, []).calls
    assert [c.name for c in calls if c.name] == ["python", "python"]
    for i in (0, 1):
        actual = "".join(c.parameters for c in calls if c.tool_index == i)
        assert json.loads(actual) == json.loads(expected[i].parameters)
        assert actual == detector.streamed_args_for_tool[i]
    assert detector.incomplete_tool_call_indices == set()


def test_arguments_are_emitted_before_argument_and_call_close():
    detector = KimiK3Detector()
    prefix = (
        TOOLS_OPEN + '<|open|>call tool="python" index="1"<|sep|>'
        '<|open|>argument key="code" type="string"<|sep|>'
    )
    first = detector.parse_streaming_increment(prefix + "first", [])
    second = detector.parse_streaming_increment("second", [])
    assert "first" in "".join(c.parameters for c in first.calls)
    assert "second" in "".join(c.parameters for c in second.calls)
    assert detector.incomplete_tool_call_indices == {0}
    assert all(c.name is None for c in second.calls)


def test_nested_object_and_array_arguments_stream_incrementally():
    """Object and array arguments emit incremental chunks before closing."""
    detector = KimiK3Detector()
    prefix = (
        TOOLS_OPEN
        + '<|open|>call tool="CallMcpTool" index="1"<|sep|>'
        + '<|open|>argument key="server" type="string"<|sep|>user-nocode-website<|close|>argument<|sep|>'
        + '<|open|>argument key="arguments" type="object"<|sep|>'
    )
    chunks = [
        prefix,
        '{"chatId": "buffer-repro", ',
        '"path": "index.html", ',
        '"contents": "<!DOCTYPE html>\\n',
        '<html lang=\\"en\\">\\n<body>',
        '<h1>Hello</h1></body></html>"}',
        "<|close|>argument<|sep|>",
        '<|open|>argument key="items" type="array"<|sep|>',
        '["alpha", ',
        '"beta"]',
        "<|close|>argument<|sep|>",
        "<|close|>call<|sep|>",
        TOOLS_CLOSE,
    ]
    step_params = []
    all_calls = []
    for chunk in chunks:
        res = detector.parse_streaming_increment(chunk, [])
        all_calls.extend(res.calls)
        step_params.append("".join(c.parameters for c in res.calls))

    assert "<!DOCTYPE html>" in step_params[3]
    assert "<html" in step_params[4]
    assert "<h1>Hello</h1>" in step_params[5]
    assert step_params[6] == ""
    assert '"alpha"' in step_params[8]
    assert '"beta"' in step_params[9]
    assert step_params[10] == ""

    # Closing markers of streamed containers attach to the next emitted fragment's source_text.
    assert any(
        c.parameters == ', "items": '
        and c.source_text.startswith("<|close|>argument<|sep|>")
        for c in all_calls
    )
    assert any(
        c.parameters == "}"
        and c.source_text == "<|close|>argument<|sep|><|close|>call<|sep|>"
        for c in all_calls
    )

    full = "".join(c.parameters for c in all_calls)
    parsed = json.loads(full)
    assert parsed == {
        "server": "user-nocode-website",
        "arguments": {
            "chatId": "buffer-repro",
            "path": "index.html",
            "contents": '<!DOCTYPE html>\n<html lang="en">\n<body><h1>Hello</h1></body></html>',
        },
        "items": ["alpha", "beta"],
    }
    assert detector.incomplete_tool_call_indices == set()
    assert detector.prev_tool_call_arr[0]["arguments"] == parsed


@pytest.mark.parametrize("size", [1, 3, 7, 23, 4096])
def test_streamed_object_and_array_edge_cases_match_non_streaming(size):
    args = {
        "empty_obj": ("object", "{}"),
        "empty_arr": ("array", "[]"),
        "ws_obj": ("object", ' \n { "nested": { "k": "v" } } '),
        "arr_bool": ("array", "[true, false, null, -12, 3.5]"),
        "bad_obj_open": ("object", "{not json"),
        "bad_obj_plain": ("object", "plain text"),
        "bad_arr_open": ("array", "[not json"),
        "bad_arr_neg": ("array", "[-x]"),
        "bad_arr_lit": ("array", "[trueish]"),
    }
    text = TOOLS_OPEN + _call_block("mcp", 1, args) + TOOLS_CLOSE
    detector = KimiK3Detector()
    _, calls = _stream(detector, _chunks(text, size), [_make_tool("mcp")])
    expected = detector.detect_and_parse(text, []).calls
    actual = "".join(c.parameters for c in calls)
    assert json.loads(actual) == json.loads(expected[0].parameters)
    assert actual == detector.streamed_args_for_tool[0]
    assert detector.incomplete_tool_call_indices == set()


@pytest.mark.parametrize(
    "arg_type,raw_value,expect_incomplete",
    [
        ("object", '{"n":1e2}', False),
        ("object", '{"a": bad}', True),
        ("array", "[1e2,2]", False),
        ("object", "{not json", False),
    ],
)
def test_streamed_object_and_array_output_is_chunking_invariant(
    arg_type, raw_value, expect_incomplete
):
    """Joined and split chunkings produce identical raw arguments and completion state."""
    text = (
        TOOLS_OPEN + _call_block("mcp", 1, {"v": (arg_type, raw_value)}) + TOOLS_CLOSE
    )
    tools = [_make_tool("mcp")]
    joined_detector = KimiK3Detector()
    _, joined_calls = _stream(joined_detector, [text], tools)
    joined_args = "".join(c.parameters for c in joined_calls)

    for size in (1, 3, 7, 23):
        split_detector = KimiK3Detector()
        _, split_calls = _stream(split_detector, _chunks(text, size), tools)
        split_args = "".join(c.parameters for c in split_calls)
        assert split_args == joined_args
        assert split_detector.incomplete_tool_call_indices == (
            joined_detector.incomplete_tool_call_indices
        )
        assert (0 in split_detector.incomplete_tool_call_indices) is expect_incomplete


def test_streamed_invalid_mid_object_does_not_abort_subsequent_calls():
    """Malformed JSON inside a streamed object leaves that call incomplete without dropping later calls."""
    detector = KimiK3Detector()
    text = (
        TOOLS_OPEN
        + _call_block("mcp", 1, {"bad": ("object", '{"a": bad}')})
        + _call_block("mcp", 2, {"ok": ("object", '{"b": 2}')})
        + TOOLS_CLOSE
    )
    _, calls = _stream(detector, _chunks(text, 5), [_make_tool("mcp")])
    assert [c.name for c in calls if c.name] == ["mcp", "mcp"]
    assert 0 in detector.incomplete_tool_call_indices
    assert 1 not in detector.incomplete_tool_call_indices
    second_args = "".join(c.parameters for c in calls if c.tool_index == 1)
    assert json.loads(second_args) == {"ok": {"b": 2}}


def test_nameless_call_is_skipped_like_non_streaming():
    text = (
        TOOLS_OPEN
        + _call_block("", 1, {"x": ("string", "a")})
        + _call_block("python", 2, {"y": ("string", "b")})
        + TOOLS_CLOSE
    )
    detector = KimiK3Detector()
    _, calls = _stream(detector, _chunks(text, 5), [_make_tool("python")])
    expected = detector.detect_and_parse(text, []).calls
    assert [c.name for c in calls if c.name] == [c.name for c in expected]
    actual = "".join(c.parameters for c in calls)
    assert json.loads(actual) == json.loads(expected[0].parameters)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
