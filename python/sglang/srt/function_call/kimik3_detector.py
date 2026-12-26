import json
import logging
import re
from typing import Any, Dict, List, Literal, Optional, Union

from xgrammar import StructuralTag

from sglang.srt.entrypoints.openai.protocol import AllowedToolChoice, Tool, ToolChoice
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.kimik3_format import (
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
    partial_suffix_len,
    strip_partial_marker_suffix,
    strip_response_wrappers,
)
from sglang.srt.function_call.kimik3_structural_tag import (
    get_kimik3_auto_tool_call_structural_tag,
    get_kimik3_json_response_structural_tag,
    get_kimik3_structural_tag,
)

logger = logging.getLogger(__name__)

_CALL_RE = re.compile(
    r"<\|open\|>call\s+(?P<attrs>(?:(?!<\|sep\|>).)*?)<\|sep\|>"
    r"(?P<body>.*?)<\|close\|>call<\|sep\|>",
    re.DOTALL,
)
_ARG_RE = re.compile(
    r"<\|open\|>argument\s+(?P<attrs>(?:(?!<\|sep\|>).)*?)<\|sep\|>"
    r"(?P<val>.*?)<\|close\|>argument<\|sep\|>",
    re.DOTALL,
)
_ATTR_RE = re.compile(r'(?P<k>\w+)="(?P<v>[^"]*)"')
_JSON_WHITESPACE = " \t\r\n"


def _unescape_attr(value: str) -> str:
    return value.replace("&quot;", '"').replace("&amp;", "&")


def _parse_attrs(attrs: str) -> dict:
    return {m["k"]: _unescape_attr(m["v"]) for m in _ATTR_RE.finditer(attrs)}


def _classify_json_container_prefix(
    *, text: str, arg_type: str
) -> Literal["pending", "stream", "fallback"]:
    """Classify an object/array argument prefix as pending, streamable JSON, or fallback."""
    i = 0
    n = len(text)
    while i < n and text[i] in _JSON_WHITESPACE:
        i += 1
    if i == n:
        return "pending"

    opener = "{" if arg_type == "object" else "["
    if text[i] != opener:
        return "fallback"

    i += 1
    while i < n and text[i] in _JSON_WHITESPACE:
        i += 1
    if i == n:
        return "pending"

    ch = text[i]
    if arg_type == "object":
        if ch == '"':
            return "stream"
        if ch == "}":
            return "pending"
        return "fallback"

    # arg_type == "array"
    if ch in ('"', "{", "["):
        return "stream"
    if ch == "]":
        return "pending"
    if "0" <= ch <= "9":
        return "stream"
    if ch == "-":
        if i + 1 >= n:
            return "pending"
        return "stream" if "0" <= text[i + 1] <= "9" else "fallback"
    rest = text[i:]
    for lit in ("true", "false", "null"):
        if rest.startswith(lit):
            if len(rest) == len(lit):
                return "pending"
            return "stream" if rest[len(lit)] in _JSON_WHITESPACE + ",]" else "fallback"
        if lit.startswith(rest):
            return "pending"
    return "fallback"


class KimiK3Detector(BaseFormatDetector):
    """Detector for the Kimi K3 XTML tool-call format.

    K3 emits tool calls in a ``tools`` channel built from dedicated special
    tokens; the plain reply lives in a preceding ``response`` channel:

    ```
    <|open|>response<|sep|>text<|close|>response<|sep|>
    <|open|>tools<|sep|>
      <|open|>call tool="name" index="1"<|sep|>
        <|open|>argument key="k" type="string"<|sep|>raw text<|close|>argument<|sep|>
      <|close|>call<|sep|>
    <|close|>tools<|sep|>
    ```

    ``type="string"`` argument values are raw text; other types are
    JSON-decoded. Attribute values reverse the template's ``&amp;``/``&quot;``
    escaping.
    """

    def __init__(self):
        super().__init__()
        self.bot_token = TOOLS_OPEN
        self.eot_token = TOOLS_CLOSE
        self._sent_normal_idx = 0
        self._tool_pos = None
        self._in_call = False
        self._argument_type = None
        self._argument_mode: Optional[
            Literal["string", "buffer", "json_pending", "json_stream"]
        ] = None
        self._argument_value = ""
        self._pending_source = ""
        self._argument_count = 0
        self.incomplete_tool_call_indices: set[int] = set()

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def supports_structural_tag(self) -> bool:
        return True

    def parses_required_natively(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError(
            "Kimi K3 uses its model-native structural tag implementation"
        )

    def get_auto_tool_call_structural_tag(
        self,
        tools: Union[List[Tool], None] = None,
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> Optional[StructuralTag]:
        return get_kimik3_auto_tool_call_structural_tag(
            tools or [],
            thinking_mode=thinking_mode,
            parallel_tool_calls=parallel_tool_calls,
        )

    def get_structural_tag(
        self,
        tools: Union[List[Tool], None] = None,
        tool_choice: Union[
            ToolChoice, AllowedToolChoice, Literal["auto", "required", "none"]
        ] = "auto",
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
        response_channel_open: bool = False,
        answer_prefilled: bool = False,
    ) -> StructuralTag:
        return get_kimik3_structural_tag(
            tools=tools or [],
            tool_choice=tool_choice,
            thinking_mode=thinking_mode,
            parallel_tool_calls=parallel_tool_calls,
            response_channel_open=response_channel_open,
            answer_prefilled=answer_prefilled,
        )

    def get_json_response_structural_tag(
        self,
        json_schema: Union[bool, Dict[str, Any]],
        thinking_mode: bool = False,
        max_whitespace_cnt: Optional[int] = None,
    ) -> StructuralTag:
        return get_kimik3_json_response_structural_tag(
            json_schema,
            thinking_mode=thinking_mode,
            max_whitespace_cnt=max_whitespace_cnt,
        )

    def _decode_call(self, attrs: str, body: str) -> dict | None:
        call_attrs = _parse_attrs(attrs)
        tool_name = call_attrs.get("tool", "")
        if not tool_name:
            return None
        arguments = {}
        for arg in _ARG_RE.finditer(body):
            arg_attrs = _parse_attrs(arg["attrs"])
            key = arg_attrs.get("key", "")
            arg_type = arg_attrs.get("type", "string")
            raw_value = arg["val"]
            if arg_type == "string":
                arguments[key] = raw_value
            else:
                try:
                    arguments[key] = json.loads(raw_value)
                except json.JSONDecodeError:
                    arguments[key] = raw_value
        return {
            "name": tool_name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        }

    def _parse_calls(self, section: str) -> List[dict]:
        return [
            call
            for m in _CALL_RE.finditer(section)
            if (call := self._decode_call(m["attrs"], m["body"])) is not None
        ]

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        open_idx = text.find(self.bot_token)
        if open_idx == -1:
            return StreamingParseResult(normal_text=strip_response_wrappers(text))
        # Computed outside the try so the error path can reuse it instead of
        # falling back to raw text, which would ship the XTML tools markup to
        # the client.
        before = strip_response_wrappers(text[:open_idx])
        try:
            section_start = open_idx + len(self.bot_token)
            close_idx = text.find(self.eot_token, section_start)
            section = (
                text[section_start:]
                if close_idx == -1
                else text[section_start:close_idx]
            )
            calls = [
                ToolCallItem(
                    tool_index=i,
                    name=call["name"],
                    parameters=call["arguments"],
                )
                for i, call in enumerate(self._parse_calls(section))
            ]
            return StreamingParseResult(normal_text=before, calls=calls)
        except Exception as e:
            logger.error("Error in Kimi K3 detect_and_parse: %s", e, exc_info=True)
            return StreamingParseResult(normal_text=before)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        try:
            open_idx = self._buffer.find(self.bot_token)
            if open_idx == -1:
                return StreamingParseResult(normal_text=self._emit_normal_text())

            normal_text = self._emit_normal_text(limit=open_idx)
            if self._tool_pos is None:
                self._tool_pos = open_idx + len(self.bot_token)
            calls = self._stream_calls()
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as e:
            logger.error(
                "Error in Kimi K3 parse_streaming_increment: %s", e, exc_info=True
            )
            # _sent_normal_idx indexes into _buffer, so it must be reset with it;
            # otherwise every later _emit_normal_text sees limit <= _sent_normal_idx
            # and silently drops the rest of the response.
            self._buffer = ""
            self._sent_normal_idx = 0
            self._tool_pos = None
            self._in_call = False
            self._argument_type = None
            self._argument_mode = None
            self._argument_value = ""
            self._pending_source = ""
            self._argument_count = 0
            return StreamingParseResult()

    def _stream_argument_value(
        self, *, remaining: str, argument_close: str, emit
    ) -> bool:
        end = remaining.find(argument_close)
        count = (
            end
            if end >= 0
            else len(remaining) - partial_suffix_len(remaining, [argument_close])
        )
        value = remaining[:count]
        self._tool_pos += count

        if self._argument_mode == "string":
            emit(fragment=json.dumps(value, ensure_ascii=False)[1:-1], source=value)
        elif self._argument_mode == "json_stream":
            if value:
                source = value + argument_close if end >= 0 else value
                emit(fragment=value, source=source)
            elif end >= 0:
                self._pending_source += argument_close
        elif self._argument_mode == "json_pending":
            self._argument_value += value
            decision = _classify_json_container_prefix(
                text=self._argument_value, arg_type=self._argument_type
            )
            if decision == "stream":
                self._argument_mode = "json_stream"
                source = (
                    self._argument_value + argument_close
                    if end >= 0
                    else self._argument_value
                )
                emit(fragment=self._argument_value, source=source)
                self._argument_value = ""
            elif decision == "fallback":
                self._argument_mode = "buffer"
        else:
            self._argument_value += value

        if end < 0:
            return False

        if self._argument_mode == "string":
            emit(fragment='"', source=argument_close)
        elif self._argument_mode != "json_stream":
            try:
                parsed_value = json.loads(self._argument_value)
            except json.JSONDecodeError:
                parsed_value = self._argument_value
            emit(
                fragment=json.dumps(parsed_value, ensure_ascii=False),
                source=self._argument_value + argument_close,
            )
        self._tool_pos += len(argument_close)
        self._argument_type = None
        self._argument_mode = None
        self._argument_value = ""
        return True

    def _stream_calls(self) -> list[ToolCallItem]:
        """Convert XTML incrementally; stream string, object, and array arguments."""
        calls = []
        argument_close = "<|close|>argument<|sep|>"
        call_close = "<|close|>call<|sep|>"

        def emit(*, fragment: str, source: str, name: str | None = None):
            if fragment or name:
                if self._pending_source:
                    source = self._pending_source + source
                    self._pending_source = ""
                self.streamed_args_for_tool[self.current_tool_id] += fragment
                calls.append(
                    ToolCallItem(
                        tool_index=self.current_tool_id,
                        name=name,
                        parameters=fragment,
                        source_text=source,
                    )
                )

        while self._tool_pos < len(self._buffer):
            remaining = self._buffer[self._tool_pos :]
            if self._argument_type is not None:
                if self._stream_argument_value(
                    remaining=remaining, argument_close=argument_close, emit=emit
                ):
                    continue
                break

            # Whitespace between XTML elements is not part of any argument.
            stripped = remaining.lstrip()
            ws_len = len(remaining) - len(stripped)
            if ws_len and self._pending_source:
                self._pending_source += remaining[:ws_len]
            self._tool_pos += ws_len
            remaining = stripped
            if self._in_call and remaining.startswith(call_close):
                emit(fragment="}", source=call_close)
                try:
                    self.prev_tool_call_arr[self.current_tool_id]["arguments"] = (
                        json.loads(self.streamed_args_for_tool[self.current_tool_id])
                    )
                except json.JSONDecodeError:
                    logger.warning(
                        "Kimi K3 streamed tool call %d produced invalid JSON arguments",
                        self.current_tool_id,
                    )
                else:
                    self.incomplete_tool_call_indices.discard(self.current_tool_id)
                self._in_call = False
                self._tool_pos += len(call_close)
                continue

            tag = "argument" if self._in_call else "call"
            header = re.match(
                rf"<\|open\|>{tag}\s+(?P<attrs>(?:(?!<\|sep\|>).)*?)<\|sep\|>",
                remaining,
                re.DOTALL,
            )
            if header is None:
                break  # Incomplete header, tools close, or malformed XTML.
            attrs = _parse_attrs(header["attrs"])
            if not self._in_call:
                name = attrs.get("tool", "")
                if not name:
                    # Skip the whole call, as the non-streaming decoder does.
                    end = remaining.find(call_close, header.end())
                    if end < 0:
                        break
                    self._tool_pos += end + len(call_close)
                    continue
                self.current_tool_id += 1
                self.prev_tool_call_arr.append({"name": name})
                self.streamed_args_for_tool.append("")
                self.incomplete_tool_call_indices.add(self.current_tool_id)
                self._argument_count = 0
                self._in_call = True
                emit(fragment="{", source=header[0], name=name)
            else:
                prefix = ", " if self._argument_count else ""
                prefix += json.dumps(attrs.get("key", ""), ensure_ascii=False) + ": "
                self._argument_type = attrs.get("type", "string")
                if self._argument_type == "string":
                    self._argument_mode = "string"
                    prefix += '"'
                elif self._argument_type in ("object", "array"):
                    self._argument_mode = "json_pending"
                else:
                    self._argument_mode = "buffer"
                emit(fragment=prefix, source=header[0])
                self._argument_count += 1
            self._tool_pos += header.end()
        return calls

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        open_idx = self._buffer.find(self.bot_token)
        if open_idx != -1:
            section = self._buffer[open_idx + len(self.bot_token) :]
            if not self._parse_calls(section):
                logger.warning(
                    "Kimi K3 tools section ended with no complete tool call; "
                    "dropping %d buffered chars",
                    len(section),
                )
            return StreamingParseResult()
        pending = self._emit_normal_text(limit=len(self._buffer))
        return StreamingParseResult(normal_text=strip_partial_marker_suffix(pending))

    def _emit_normal_text(self, limit: int | None = None) -> str:
        if limit is None:
            holdback = partial_suffix_len(
                self._buffer,
                [self.bot_token, RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE],
            )
            limit = len(self._buffer) - holdback
        if limit <= self._sent_normal_idx:
            return ""
        pending = self._buffer[self._sent_normal_idx : limit]
        for marker in (RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE):
            if marker in pending:
                pending = pending.replace(marker, "")
        self._sent_normal_idx = limit
        return pending
