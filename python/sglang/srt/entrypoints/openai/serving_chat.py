from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from enum import Enum
from hashlib import sha256
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
)

from sglang.srt.runtime_context import get_disagg, get_model, get_serving


class ThinkingMode(str, Enum):
    """Mode for message encoding - chat vs thinking/reasoning."""

    CHAT = "chat"
    THINKING = "thinking"


import jinja2
import orjson
from fastapi import HTTPException, Request
from pydantic import ValidationError

try:
    from mistral_common.exceptions import MistralCommonException

    _MISTRAL_COMMON_ERRORS: tuple[type[BaseException], ...] = (MistralCommonException,)
except ImportError:
    _MISTRAL_COMMON_ERRORS = ()

_CHAT_TEMPLATE_CLIENT_ERRORS: tuple[type[BaseException], ...] = (
    jinja2.TemplateError,
    TypeError,
) + _MISTRAL_COMMON_ERRORS
from fastapi.responses import ORJSONResponse, StreamingResponse
from jsonschema import SchemaError

from sglang.srt.cache_accounting.gt import GT_HEADER, format_gt_header
from sglang.srt.constrained.json_schema_validation import (
    validate_xgrammar_json_schema,
)
from sglang.srt.entrypoints.openai import (
    chat_encoding,
    chat_encoding_adapters,
    chat_migration,
    encoding_dsv32,
)
from sglang.srt.entrypoints.openai.kimi_token_provenance import (
    MISSING_LOGPROB,
    KimiStandardLogprobs,
    KimiTokenProvenance,
    align_token_logprobs,
    place_event_values,
)
from sglang.srt.entrypoints.openai.parallel_prompt_encode import (
    encode_prompt_segments,
    parallel_prompt_encode,
)
from sglang.srt.entrypoints.openai.protocol import (
    CacheUsage,
    AllowedToolChoice,
    ChatCompletionMessageContentTextPart,
    ChatCompletionMessageContentVideoPart,
    ChatCompletionMessageGenericParam,
    ChatCompletionMessageUserParam,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatCompletionTokenLogprob,
    ChatMessage,
    ChoiceLogprobs,
    CompletionTokensDetails,
    DeltaMessage,
    ErrorResponse,
    FunctionResponse,
    MessageProcessingResult,
    PromptTokensDetails,
    ResponseParserProtocol,
    ResponsesRequest,
    SglExt,
    ThinkingParam,
    Tool,
    ToolCall,
    ToolCallConstraint,
    ToolCallProcessingResult,
    ToolChoice,
    TopLogprob,
    UsageInfo,
)
from sglang.srt.entrypoints.openai.serving_base import (
    OpenAIServingBase,
    warn_if_slow_preprocessing,
)
from sglang.srt.entrypoints.openai.sse_utils import build_sse_content
from sglang.srt.entrypoints.openai.usage_processor import UsageProcessor
from sglang.srt.entrypoints.openai.utils import (
    cached_tokens_details_from_dict,
    process_cached_tokens_details_from_ret,
    process_hidden_states_for_response,
    process_hidden_states_from_ret,
    process_routed_experts_from_ret,
    process_spec_tokens_details_from_ret,
    should_include_usage,
    spec_tokens_details_from_meta_info,
    token_id_to_bytes,
)
from sglang.srt.entrypoints.request_headers import apply_header_overrides
from sglang.srt.environ import envs
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.glm47_moe_detector import Glm47MoeDetector
from sglang.srt.function_call.json_array_parser import JsonArrayParser
from sglang.srt.function_call.kimi_k3_tool_schema import (
    KimiK3ToolSchemaInternalError,
    WalleBusyError,
    WalleCrashError,
    WalleTimeoutError,
    check_walle_installed,
    needs_canonical_parameters,
    resolve_kimi_k3_response_schema,
    resolve_kimi_k3_tool_schemas,
)
from sglang.srt.function_call.kimik3_detector import KimiK3Detector
from sglang.srt.function_call.kimik3_format import (
    MESSAGE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    THINK_OPEN,
    TOOLS_OPEN,
)
from sglang.srt.function_call.utils import (
    check_tool_parameters_schema,
    get_json_schema_constraint,
    normalize_json_schema_types,
    strip_structural_tag_excludes,
    without_schema_identifiers,
)
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.models.unlimited_ocr_v2_support.chat import ChatDocSplitter
from sglang.srt.observability.req_time_stats import monotonic_time
from sglang.srt.parser.conversation import generate_chat_conv
from sglang.srt.parser.hunyuan_reasoning import (
    normalize_hunyuan_reasoning_effort,
    uses_hunyuan_reasoning_effort,
)
from sglang.srt.parser.jinja_template_utils import (
    MEDIA_URL_PART_TYPES,
    jinja_template_reads_reasoning_content,
    process_content_for_template_format,
)
from sglang.srt.parser.python_chat_template import render_chat_segments
from sglang.srt.parser.reasoning_parser import (
    IQuestQ1ReasoningDetector,
    ReasoningParser,
)
from sglang.srt.parser.response_template import (
    GRAMMAR_AFTER_REASONING,
    GRAMMAR_AT_ANSWER,
    GRAMMAR_FROM_START,
    ResponseTemplateReasoningDetector,
    ResponseTemplateToolDetector,
    configure_response_template_request,
    grammar_holds_calls,
    tool_close_tokens,
)
from sglang.srt.parser.template_detection import detect_inline_system_support
from sglang.srt.sampling.sampling_params import (
    append_request_stop_token_sequence,
    clear_request_conditional_token_ban,
    set_request_conditional_token_ban,
    set_request_reasoning_end_token_ids,
    set_request_reasoning_in_grammar,
    set_request_tool_calls_start,
)
from sglang.srt.utils.weight_versions import build_endpoint_weight_version_metadata
from sglang.utils import convert_json_schema_to_str

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.parser.template_manager import TemplateManager

logger = logging.getLogger(__name__)

_UNSET = object()

_MEDIA_CONTENT_PART_TYPES = frozenset({"image_url", "video_url", "audio_url"})


_CHAT_TEMPLATE_CACHE_MAX_SIZE = 128

_KIMI_K3_MAX_VIDEO_INPUTS = 2


@contextmanager
def _walle_http_errors() -> Iterator[None]:
    try:
        yield
    except WalleBusyError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Schema validation is busy: {exc}",
        ) from None
    except (WalleCrashError, WalleTimeoutError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


def _truncate_kimi_k3_videos(messages: List[Dict[str, Any]]) -> None:
    """Keep only the latest two K3 video parts across the whole request.

    K3 receives the complete conversation on every chat request, so the
    ordering here naturally covers both same-turn and multi-turn inputs.
    Removing old parts before encoding keeps the rendered placeholders and
    the extracted ``video_data`` list aligned.
    """
    # Only list content holds parts; iterating a str content walks its chars.
    video_count = sum(
        1
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") == "video_url"
    )
    to_drop = max(0, video_count - _KIMI_K3_MAX_VIDEO_INPUTS)
    if not to_drop:
        return

    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        kept = []
        for part in content:
            is_video = isinstance(part, dict) and part.get("type") == "video_url"
            if is_video and to_drop:
                to_drop -= 1
                continue
            kept.append(part)
        message["content"] = kept


def _incomplete_tool_call_indices(parser) -> set[int]:
    detector = getattr(parser, "detector", parser)
    return getattr(detector, "incomplete_tool_call_indices", set())


def normalize_tool_content(role: str, content):
    """Normalize tool message content from OpenAI array format to plain string.

    OpenAI clients may send tool content as a list of content parts
    (e.g. [{"type":"text","text":"..."}]) but most chat templates expect
    a plain string for tool messages. Only flatten when ALL items are
    pure OpenAI text parts; preserve lists containing non-text-type items
    that some templates intentionally iterate over.
    """
    if role != "tool" or not isinstance(content, list):
        return content
    parts = content
    is_openai_text_parts = all(
        (isinstance(p, dict) and p.get("type") == "text") or isinstance(p, str)
        for p in parts
    )
    if is_openai_text_parts:
        text_parts = [p.get("text", "") if isinstance(p, dict) else p for p in parts]
        return " ".join(text_parts)
    return content


def parse_tool_call_arguments(arguments: str) -> dict[str, Any]:
    """Parse OpenAI tool call arguments for chat templates."""
    try:
        parsed_arguments = orjson.loads(arguments)
    except orjson.JSONDecodeError as exc:
        raise ValueError(
            "Assistant tool call function.arguments must be valid JSON."
        ) from exc

    if not isinstance(parsed_arguments, dict):
        raise ValueError(
            "Assistant tool call function.arguments must be a JSON object."
        )

    return parsed_arguments


def normalize_assistant_tool_call_arguments(
    message: dict[str, Any], *, strict: bool = True
) -> None:
    """Normalize assistant history tool call arguments in-place."""
    if message.get("role") != "assistant" or not isinstance(
        message.get("tool_calls"), list
    ):
        return

    for item in message["tool_calls"]:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            continue
        if "arguments" in function and isinstance(function["arguments"], str):
            try:
                function["arguments"] = parse_tool_call_arguments(function["arguments"])
            except ValueError:
                if strict:
                    raise


def _extract_max_dynamic_patch(request: ChatCompletionRequest):
    img_vals = []
    vid_vals = []
    for msg in request.messages or []:
        content = getattr(msg, "content", None)
        if not isinstance(content, list):
            continue
        for part in content:
            # pydantic object or dict type
            if getattr(part, "type", None) == "image_url":
                iu = getattr(part, "image_url", None)
                mdp = getattr(iu, "max_dynamic_patch", None) if iu else None
                if mdp is not None:
                    img_vals.append(int(mdp))
            elif getattr(part, "type", None) == "video_url":
                vu = getattr(part, "video_url", None)
                mdp = getattr(vu, "max_dynamic_patch", None) if vu else None
                if mdp is not None:
                    vid_vals.append(int(mdp))

    # TODO(yuan-luo): per-item max_dynamic_patch for both image and video
    img_max_dynamic_patch = min(img_vals) if img_vals else None
    vid_max_dynamic_patch = min(vid_vals) if vid_vals else None
    return img_max_dynamic_patch, vid_max_dynamic_patch


KIMI_K3_IMAGE_PLACEHOLDER = "<|kimi_image_placeholder|>"
KIMI_K3_IMAGE_PLACEHOLDER_ESCAPED = "<| kimi_image_placeholder |>"
_KIMI_K3_TEXT_PART_TYPES = ("text", "input_text")


# K3 exposes three thinking tiers and K3.1 adds "medium". The OpenAI tiers map
# onto the nearest one so a standard client is neither rejected nor silently
# upgraded to the strongest tier; a float is an sglang extension K3 cannot
# express at all.
_KIMI_K3_EFFORT_TIERS = {
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}
_KIMI_K31_EFFORT_TIERS = {**_KIMI_K3_EFFORT_TIERS, "medium": "medium"}


def kimi_k3_thinking_effort(
    reasoning_effort: Any, tiers: dict = _KIMI_K3_EFFORT_TIERS
) -> Optional[str]:
    """Map a request's reasoning effort onto K3's thinking_effort, or None."""
    if reasoning_effort is None or reasoning_effort == "none":
        return None
    if isinstance(reasoning_effort, str) and reasoning_effort in tiers:
        return tiers[reasoning_effort]
    supported = ", ".join(repr(t) for t in dict.fromkeys(tiers.values()))
    raise ValueError(
        f"Kimi K3 supports reasoning_effort {supported} (the other OpenAI tiers "
        f"map onto them); got {reasoning_effort!r}."
    )


def _append_stop(sampling_params: dict[str, Any], stop_str: str) -> None:
    stop = sampling_params.get("stop") or []
    stop = [stop] if isinstance(stop, str) else list(stop)
    if stop_str not in stop:
        stop.append(stop_str)
    sampling_params["stop"] = stop


def neutralize_kimi_k3_image_placeholder(text: str) -> str:
    return text.replace(KIMI_K3_IMAGE_PLACEHOLDER, KIMI_K3_IMAGE_PLACEHOLDER_ESCAPED)


def neutralize_kimi_k3_image_placeholder_value(value: Any) -> Any:
    if isinstance(value, str):
        return neutralize_kimi_k3_image_placeholder(value)
    if isinstance(value, list):
        return [neutralize_kimi_k3_image_placeholder_value(item) for item in value]
    if isinstance(value, dict):
        return {
            key: neutralize_kimi_k3_image_placeholder_value(item)
            for key, item in value.items()
        }
    return value


def kimi_k3_partial_message(
    request: ChatCompletionRequest,
) -> Optional[ChatCompletionMessageGenericParam]:
    """The final assistant message a request asks Kimi K3 to continue, if any.

    Moonshot's partial mode marks it with ``partial: true``, and
    ``continue_final_message`` asks the same of whatever assistant message
    comes last. As on Moonshot, the flag means nothing on any other message.
    With precomputed input_ids, the flagged message describes the channel
    already open in that token sequence.
    """
    messages = getattr(request, "messages", None)
    if not messages:
        return None
    message = messages[-1]
    if message.role != "assistant":
        return None
    if request.continue_final_message or message.partial is True:
        return message
    return None


def _kimi_k3_text_parts(content: Any) -> list[str]:
    """The non-empty texts of a message's content: the string, or its text parts."""
    if isinstance(content, str):
        return [content] if content else []
    texts = []
    for part in content or []:
        if isinstance(part, dict):
            part_type, text = part.get("type"), part.get("text")
        else:
            part_type = getattr(part, "type", None)
            text = getattr(part, "text", None)
        if part_type in _KIMI_K3_TEXT_PART_TYPES and text:
            texts.append(text)
    return texts


def _kimi_k3_partial_opens_response(request: ChatCompletionRequest) -> bool:
    """Whether the rendered partial leaves the response channel open."""
    partial = kimi_k3_partial_message(request)
    return partial is not None and (
        not (request.chat_template_kwargs or {}).get("thinking", True)
        or not partial.reasoning_content
        or bool(_kimi_k3_text_parts(partial.content))
    )


def kimi_k3_partial_answer_prefilled(request: ChatCompletionRequest) -> bool:
    """Whether the response channel the prompt leaves open already holds answer
    text, so output constraints must allow the answer to go on from there."""
    partial = kimi_k3_partial_message(request)
    return partial is not None and bool(_kimi_k3_text_parts(partial.content))


def _kimi_k3_open_tag(tag: str, attrs: tuple = ()) -> list[tuple[str, bool]]:
    # Split exactly as the K3 encoder splits a tag: only the markers are control
    # tokens, and the tag name and each attribute piece are encoded on their own.
    segments = [("<|open|>", True), (tag, False)]
    for key, value in attrs:
        escaped = str(value).replace("&", "&amp;").replace('"', "&quot;")
        segments += [(f" {key}", False), ('="', False)]
        if escaped:
            segments.append((escaped, False))
        segments.append(('"', False))
    segments.append(("<|sep|>", True))
    return segments


def kimi_k3_partial_segments(
    message: Dict[str, Any], thinking: bool
) -> list[tuple[str, bool]]:
    """Reopen a partial assistant message for K3 to continue.

    Renders the message as the K3 encoder renders an assistant message, left
    open where the continuation starts: the think channel for reasoning without
    answer text while thinking, the response channel otherwise. Thinking off
    drops the reasoning, as the encoder does. Each segment is ``(text,
    is_control)``, and client text never becomes control tokens.
    """
    attrs = (("role", "assistant"),)
    if message.get("name"):
        attrs += (("name", message["name"]),)
    segments = _kimi_k3_open_tag("message", attrs)
    answer = [(text, False) for text in _kimi_k3_text_parts(message.get("content"))]
    reasoning = message.get("reasoning_content")
    if thinking and reasoning:
        segments += _kimi_k3_open_tag("think") + [(reasoning, False)]
        if not answer:
            return segments
        segments += [("<|close|>", True), ("think", False), ("<|sep|>", True)]
    return segments + _kimi_k3_open_tag("response") + answer


_KIMI_K3_TOOL_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,255}")


def _validate_kimi_k3_message_tools(request: ChatCompletionRequest) -> str | None:
    """Message-level tool rules of the Kimi-K3 encoding, which renders such
    tools only from a system message without content."""
    for index in request._message_tools_indices:
        message = request.messages[index]
        if message.role not in ("system", "developer"):
            return (
                f"messages[{index}]: only a system or developer message can "
                f"declare tools, got role {message.role!r}."
            )
        if message.content:
            return f"messages[{index}]: a message that declares tools must have no content."
        for tool in message.tools:
            # `type` defaults to "function", so a missing one must be caught here.
            if tool.type != "function" or "type" not in tool.model_fields_set:
                return f"messages[{index}]: tool 'type' must be 'function'."
            name = tool.function.name
            if not _KIMI_K3_TOOL_NAME_RE.fullmatch(name):
                return (
                    f"messages[{index}]: invalid tool name {name!r}: it must start "
                    "with a letter or '_', contain only letters, digits, '_' or "
                    "'-', and be at most 256 characters."
                )
    return None


_M3_THINKING_TYPES = ("adaptive", "enabled", "disabled")
_M3_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _validate_minimax_m3_request(request: ChatCompletionRequest) -> str | None:
    """Request rules of the M3 serving contract that the chat template cannot enforce."""
    thinking = request.thinking
    if thinking is not None:
        thinking_type = thinking.get("type") if isinstance(thinking, dict) else None
        if thinking_type not in _M3_THINKING_TYPES:
            return (
                "thinking.type must be 'adaptive', 'enabled' or 'disabled', "
                f"got {thinking_type!r}."
            )
    effort = request.reasoning_effort
    if effort is None:
        effort = (request.chat_template_kwargs or {}).get("reasoning_effort")
    if effort is not None and effort not in _M3_REASONING_EFFORTS:
        return (
            f"reasoning_effort must be one of {', '.join(_M3_REASONING_EFFORTS)}, "
            f"got {effort!r}."
        )
    root_positions = [
        position
        for position, message in enumerate(request.messages)
        if message.role == "root"
    ]
    if root_positions not in ([], [0]):
        return "A root message must be the first message, and at most one is allowed."
    return _tool_call_pairing_error(request.messages)


def _tool_call_pairing_error(messages: list) -> str | None:
    """Every assistant tool call is answered by exactly one following tool message,
    unless that assistant message is the last one."""
    pending: set[str] | None = None
    unpaired_ids = False
    for message in messages:
        if message.role == "tool":
            if unpaired_ids:
                continue
            if pending is None:
                return (
                    "A tool message must follow an assistant message with tool_calls."
                )
            if message.tool_call_id not in pending:
                return (
                    f"tool_call_id {message.tool_call_id!r} does not match an "
                    "unanswered tool call."
                )
            pending.discard(message.tool_call_id)
            continue
        if pending:
            return f"Tool calls {sorted(pending)} have no tool message answering them."
        pending, unpaired_ids = None, False
        if (
            isinstance(message, ChatCompletionMessageGenericParam)
            and message.role == "assistant"
            and message.tool_calls
        ):
            call_ids = [call.id for call in message.tool_calls]
            # Calls without ids cannot be paired; leave their results unchecked.
            unpaired_ids = None in call_ids
            pending = None if unpaired_ids else set(call_ids)
    if pending and messages[-1].role == "tool":
        return f"Tool calls {sorted(pending)} have no tool message answering them."
    return None


def _normalize_minimax_m3_request(request: ChatCompletionRequest) -> None:
    """Map the thinking config and effort aliases onto what the M3 template reads."""
    template_kwargs = dict(request.chat_template_kwargs or {})
    # A template-kwargs effort would override the normalized one when rendering;
    # entry points that skip the request conversion still carry it here.
    kwargs_effort = template_kwargs.pop("reasoning_effort", None)
    effort = (
        request.reasoning_effort
        if request.reasoning_effort is not None
        else kwargs_effort
    )
    if request.thinking is not None:
        template_kwargs.setdefault("thinking_mode", request.thinking["type"])
    if template_kwargs.get("thinking_mode") == "disabled":
        # An effort means nothing once thinking is off.
        effort = None
    request.reasoning_effort = effort if effort in _M3_REASONING_EFFORTS else None
    request.chat_template_kwargs = template_kwargs


def _extract_video_question(request: ChatCompletionRequest) -> str | None:
    """Return text paired with a video in the last user turn."""
    for message in reversed(request.messages or []):
        if not isinstance(message, ChatCompletionMessageUserParam):
            continue
        content = message.content
        if not isinstance(content, list):
            continue
        has_video = any(
            isinstance(part, ChatCompletionMessageContentVideoPart) for part in content
        )
        if not has_video:
            continue
        return "".join(
            part.text
            for part in content
            if isinstance(part, ChatCompletionMessageContentTextPart)
        )
    return None


def _build_video_config(request: ChatCompletionRequest) -> dict[str, Any] | None:
    """Build request-scoped video processor config without model-specific fields."""
    config = dict(request.video_config or {})
    question = _extract_video_question(request)
    if question is not None:
        # Internal metadata derived from the message must not be overridden by
        # a model-specific public processor option.
        config["_question"] = question
    return config or None


class OpenAIServingChat(OpenAIServingBase):
    """Handler for /v1/chat/completions requests"""

    supports_process_preprocessing = True
    # Private request attrs set during conversion that later stages read
    # (see process_request_preprocessor._replayed_private_attrs).
    process_preprocessing_private_attrs = ("_kimi_k3_generation_prefix_ids",)
    _default_sampling_params_logged = False
    _KIMI_K3_GENERATION_STUB_TOKENS = 3
    # (think, (<|open|>, <|close|>)) token ids, resolved on first use.
    _kimi_k3_think_ban_rule_cache: Any = _UNSET

    async def handle_request(self, request, raw_request):
        if self._doc_splitter is not None:
            return await self._doc_splitter.handle_request(request, raw_request)
        return await super().handle_request(request, raw_request)

    def __init__(
        self,
        tokenizer_manager: TokenizerManager,
        template_manager: TemplateManager,
    ):
        super().__init__(tokenizer_manager)
        self.template_manager = template_manager
        self.tool_call_parser = self.tokenizer_manager.config_value("tool_call_parser")
        self.reasoning_parser = self.tokenizer_manager.config_value("reasoning_parser")
        self.default_chat_template_kwargs = (
            get_serving().default_chat_template_kwargs or {}
        )
        self._reasoning_detector = None
        # K3 marker -> its special-token ids, or None to stop on the text.
        self._kimi_k3_marker_ids: dict[str, list[int] | None] = {}
        if self.reasoning_parser:
            try:
                rp = ReasoningParser(
                    model_type=self.reasoning_parser,
                    stream_reasoning=True,
                    tokenizer=self.tokenizer_manager.tokenizer,
                )
                self._reasoning_detector = rp.detector
            except ValueError as e:
                logger.warning(
                    "Failed to initialize reasoning detector for parser '%s': %s",
                    self.reasoning_parser,
                    e,
                )

        # Get default sampling parameters from model's generation config
        self.default_sampling_params = (
            self.tokenizer_manager.model_config.get_default_sampling_params()
        )
        if (
            self.default_sampling_params
            and not OpenAIServingChat._default_sampling_params_logged
        ):
            logger.info(
                f"Using default chat sampling params from model generation config: {self.default_sampling_params}",
            )
            OpenAIServingChat._default_sampling_params_logged = True

        # Check if the model is a GPT-OSS model
        self.is_gpt_oss = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type == "gpt_oss"
        )
        self.is_gemma4 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type
            in ("gemma4", "gemma4_unified")
        )
        self.is_minimax_m3 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type
            == "minimax_m3_vl"
        )

        # Which Python-based chat encoder (if any) bypasses apply_chat_template.
        # Values: "dsv32", "dsv4", or custom values set by subclass. None for default.
        self.chat_encoding_spec = self._resolve_chat_encoding_spec()
        self.supports_inline_system = self._resolve_inline_system_support()
        self._encoding_adapter = self._build_chat_encoding_adapter()
        if self._resolves_kimi_k3_tool_schemas():
            check_walle_installed()

        # Per-request response parser for custom decoding (set by _encode_messages)
        self._response_parser: ResponseParserProtocol | None = None

        # Probe whether ``encode("")`` returns specials. If it does, we must
        # keep ``add_special_tokens=False`` at the chat-template encode site
        # to avoid double BOS; otherwise the kwarg is a no-op and dropping it
        # lets slow tokenizers (e.g. Kimi's TikTokenTokenizer) stay on the
        # fast internal path.
        try:
            self._tokenizer_auto_adds_specials = (
                len(self.tokenizer_manager.tokenizer.encode("")) > 0
            )
        except Exception:
            self._tokenizer_auto_adds_specials = True
        self._prompt_text_round_trip_is_lossy = self._probe_prompt_text_round_trip()
        self._template_reads_reasoning_content = (
            self._chat_template_reads_reasoning_content()
        )
        self._chat_template_cache: OrderedDict[bytes, tuple[tuple[int, ...], str]] = (
            OrderedDict()
        )
        self._doc_splitter = ChatDocSplitter.for_model(
            self, handle_window=super().handle_request
        )

    def _probe_prompt_text_round_trip(self) -> bool:
        """Does rendering the chat template to text and re-encoding lose anything?

        mistral_common tokenizers emit control tokens ([INST],
        [AVAILABLE_TOOLS], ...) that have no text form. Rendering to a string
        turns them into literal characters and re-encoding also prepends a
        second BOS, so the model sees the letters "AVAILABLE_TOOLS" instead of
        the control token that frames the tool block. Encoding straight to ids
        is the only faithful route on such tokenizers, so compare the two here
        once and remember which to trust.
        """
        probe = [{"role": "user", "content": "x"}]
        try:
            tokenizer = self.tokenizer_manager.tokenizer
            rendered = tokenizer.apply_chat_template(
                probe, tokenize=False, add_generation_prompt=True, return_dict=False
            )
            encode_kwargs = (
                {"add_special_tokens": False}
                if self._tokenizer_auto_adds_specials
                else {}
            )
            via_text = tokenizer.encode(rendered, **encode_kwargs)
            via_ids = tokenizer.apply_chat_template(
                probe, tokenize=True, add_generation_prompt=True, return_dict=False
            )
            return list(via_text) != list(via_ids)
        except Exception:
            # A template that needs kwargs this probe does not supply tells us
            # nothing; keep the long-standing text path.
            return False

    def _chat_template_reads_reasoning_content(self) -> bool:
        template = self.default_chat_template_kwargs.get("chat_template")
        if template is None and self.tokenizer_manager.tokenizer is not None:
            template = self.tokenizer_manager.tokenizer.chat_template
        return jinja_template_reads_reasoning_content(template)

    def _handle_last_assistant_message(
        self,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """
        Handle continue_final_message feature: separate final assistant message.

        If continue_final_message is enabled and the last message is from assistant,
        extract its content and remove it from the message list.
        If continue_final_message is False and the last message is from assistant,
        convert it to a user message to ensure the last message is always from user.

        Only processes text-based content (strings), ignoring multimodal content (lists).

        Args:
            messages: List of message dictionaries
            request: ChatCompletionRequest with continue_final_message flag

        Returns:
            Tuple of (processed_messages, assistant_prefix)
            - processed_messages: Messages with last assistant message handled appropriately
            - assistant_prefix: Content of the last assistant message (string only), or None
        """
        assistant_prefix = None
        if messages and messages[-1].get("role") == "assistant":
            last_content = messages[-1].get("content")
            # Only process string content, ignore multimodal content (lists)
            if isinstance(last_content, str):
                if request.continue_final_message:
                    # Extract content and remove the assistant message
                    assistant_prefix = last_content
                    messages = messages[:-1]
                else:
                    # Convert the last assistant message to user message
                    messages[-1] = {"role": "user", "content": last_content}
        return messages, assistant_prefix

    def _append_assistant_prefix_to_prompt_ids(
        self, prompt_ids: list[int], assistant_prefix: str
    ) -> list[int]:
        """
        Append assistant prefix to prompt_ids.

        Args:
            prompt_ids: Current prompt token IDs
            assistant_prefix: Assistant message content to append

        Returns:
            Updated prompt_ids with assistant prefix appended
        """
        detector = self._reasoning_detector
        if isinstance(detector, ResponseTemplateReasoningDetector):
            prompt = self.tokenizer_manager.tokenizer.decode(
                prompt_ids,
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
            )
            assistant_prefix = detector.answer_opener(prompt) + assistant_prefix
        encoded = self.tokenizer_manager.tokenizer.encode(assistant_prefix)
        if encoded and encoded[0] == self.tokenizer_manager.tokenizer.bos_token_id:
            encoded = encoded[1:]
        return prompt_ids + encoded

    def _resolve_inline_system_support(self) -> bool:
        if self.chat_encoding_spec is not None:
            return chat_encoding.spec_supports_inline_system(self.chat_encoding_spec)
        if self.template_manager.chat_template_name is not None:
            return False
        python_template = self.template_manager.python_chat_template
        if python_template is not None:
            return python_template.supports_inline_system
        tokenizer = self.tokenizer_manager.tokenizer
        return tokenizer is not None and detect_inline_system_support(
            tokenizer.chat_template
        )

    def _resolves_kimi_k3_tool_schemas(self) -> bool:
        return envs.SGLANG_ENABLE_KIMI_K3_WALLE.get() and (
            self.chat_encoding_spec == "kimi_k3" or self.tool_call_parser == "kimi_k3"
        )

    def _resolve_chat_encoding_spec(self) -> str | None:
        """Determine which chat encoding spec to use.

        Override in subclass to add custom encoding specs.
        """
        return chat_encoding.resolve_chat_encoding_spec(
            hf_config=self.tokenizer_manager.model_config.hf_config,
            tokenizer=self.tokenizer_manager.tokenizer,
            tool_call_parser=self.tool_call_parser,
        )

    @property
    def encoding_adapter(self) -> Optional[chat_encoding_adapters.ChatEncodingAdapter]:
        return self._encoding_adapter

    def _build_chat_encoding_adapter(
        self,
    ) -> Optional[chat_encoding_adapters.ChatEncodingAdapter]:
        if not chat_encoding_adapters.has_chat_encoding_adapter(
            self.chat_encoding_spec
        ):
            return None
        return chat_encoding_adapters.build_chat_encoding_adapter(
            chat_encoding_adapters.ChatEncodingAdapterContext(
                chat_encoding_spec=self.chat_encoding_spec,
                tokenizer=self.tokenizer_manager.tokenizer,
                reasoning_parser=self.reasoning_parser,
                tool_call_parser=self.tool_call_parser,
                chat_hooks=chat_encoding_adapters.ChatOutputHooks(
                    thinking_requested=self._thinking_requested,
                    tool_call_parsing_active=self._tool_call_parsing_active,
                    history_tool_calls_count=self._get_history_tool_calls_cnt,
                    tool_call_id=self._process_tool_call_id,
                ),
                hf_config=self.tokenizer_manager.model_config.hf_config,
                model_path=self.tokenizer_manager.model_path,
                revision=get_model().revision,
                default_chat_template_kwargs=get_serving().default_chat_template_kwargs,
            )
        )

    def _encoding_output(
        self,
    ) -> Optional[chat_encoding_adapters.ChatEncodingOutputAdapter]:
        if self._encoding_adapter is None:
            return None
        return self._encoding_adapter.output

    def _request_id_prefix(self) -> str:
        return "chatcmpl-"

    def _kimi_k3_effort_tiers(self) -> dict:
        """K3.1 adds a native "medium" thinking tier on top of K3's three."""
        model_type = getattr(
            self.tokenizer_manager.model_config.hf_config, "model_type", None
        )
        if model_type == "kimi_k31":
            return _KIMI_K31_EFFORT_TIERS
        return _KIMI_K3_EFFORT_TIERS

    def _effective_tools(self, request: ChatCompletionRequest) -> list[Tool]:
        tools = list(request.tools or [])
        for message in request.messages:
            if (
                isinstance(message, ChatCompletionMessageGenericParam)
                and message.role in ("root", "system", "developer")
                and message.tools
            ):
                tools.extend(message.tools)
        return tools

    def _prepare_kimi_k3_messages(
        self,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
    ) -> tuple[list[dict[str, Any]], int, dict[str, Any] | None]:
        """Normalize messages for the K3 encoder.

        Returns the messages to render, their media count and, when the request
        continues its final assistant message, that message split off.
        """
        _truncate_kimi_k3_videos(messages)
        media_count = 0
        for index, message in enumerate(messages):
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    part_type = part.get("type")
                    if part_type in _KIMI_K3_TEXT_PART_TYPES:
                        parts.append(
                            {
                                "type": "text",
                                "text": neutralize_kimi_k3_image_placeholder(
                                    part["text"]
                                ),
                            }
                        )
                    elif part_type in ("image_url", "input_image"):
                        image = part.get("image_url") or {}
                        if isinstance(image, str):
                            image = {"url": image, "detail": part.get("detail")}
                        parts.append({"type": "image_url", "image_url": image})
                        media_count += 1
                    elif part_type == "video_url":
                        video = part.get("video_url") or {}
                        if isinstance(video, str):
                            video = {"url": video}
                        # K3's chat encoder only recognizes image parts. Emit one
                        # structural media placeholder here; the multimodal
                        # processor expands it into timestamped video chunks.
                        parts.append({"type": "image_url", "image_url": video})
                        media_count += 1
                message["content"] = parts
            elif isinstance(content, str):
                message["content"] = neutralize_kimi_k3_image_placeholder(content)
            elif content is None:
                message["content"] = ""

            if message.get("role") == "assistant":
                for key in ("reasoning_content", "reasoning"):
                    if key in message:
                        message[key] = neutralize_kimi_k3_image_placeholder_value(
                            message[key]
                        )
                for tool_call in message.get("tool_calls") or []:
                    function = (
                        tool_call.get("function")
                        if isinstance(tool_call, dict)
                        else None
                    )
                    if isinstance(function, dict) and "arguments" in function:
                        function["arguments"] = (
                            neutralize_kimi_k3_image_placeholder_value(
                                function["arguments"]
                            )
                        )

            source = request.messages[index]
            if (
                isinstance(source, ChatCompletionMessageGenericParam)
                and source.role in ("system", "developer")
                and source.tools
            ):
                message["tools"] = [
                    tool.model_dump(exclude_unset=True, by_alias=True)
                    for tool in source.tools
                ]
            if message.get("role") == "developer":
                message["role"] = "system"

        if self._validated_kimi_k3_partial_message(request) is None:
            return messages, media_count, None
        partial = messages.pop()
        return messages, media_count, partial

    @staticmethod
    def _validated_kimi_k3_partial_message(
        request: ChatCompletionRequest,
    ) -> Optional[ChatCompletionMessageGenericParam]:
        partial = kimi_k3_partial_message(request)
        if partial is None:
            return None
        position = len(request.messages) - 1
        if partial.tool_calls:
            raise ValueError(
                f"Invalid request: the partial assistant message at position "
                f"{position} must not have tool_calls"
            )
        content = partial.content
        if isinstance(content, list) and any(
            part.type not in _KIMI_K3_TEXT_PART_TYPES for part in content
        ):
            raise ValueError(
                f"Invalid request: the partial assistant message at position "
                f"{position} must have only text content"
            )
        if not (
            _kimi_k3_text_parts(content) or partial.reasoning_content or partial.name
        ):
            raise ValueError(
                f"Invalid request: the message at position {position} with role "
                "'assistant' must not be empty"
            )
        # K3 applies length options to history before we append the open channel.
        kwargs = request.chat_template_kwargs or {}
        if (
            kwargs.get("truncation") and kwargs.get("max_length") is not None
        ) or kwargs.get("padding") == "max_length":
            raise ValueError(
                "Kimi K3 partial assistant messages do not support truncation with "
                "max_length or padding='max_length' in chat_template_kwargs."
            )
        return partial

    def _encode_messages(
        self,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        thinking_mode: ThinkingMode,
        tools: list[dict] | None = None,
        *,
        image_data: list,
    ) -> list[int] | None:
        """Encode messages for custom chat_encoding_spec values.

        Returns prompt_ids if handled, None to use default encoding.
        """
        if self._encoding_adapter is not None:
            return self._encoding_adapter.encode_messages(
                messages=messages,
                request=request,
                tools=tools,
                thinking=thinking_mode == ThinkingMode.THINKING,
                image_data=image_data,
            )
        if self.chat_encoding_spec == "kimi_k3":
            messages, media_count, partial = self._prepare_kimi_k3_messages(
                messages, request
            )
            template_kwargs = dict(request.chat_template_kwargs or {})
            template_kwargs.pop("tokenize", None)
            template_kwargs.pop("return_dict", None)
            template_kwargs.pop("image_prompts", None)
            template_kwargs.pop("add_generation_prompt", None)
            for key in ("conversation", "tools"):
                if key in template_kwargs:
                    raise ValueError(
                        f"chat_template_kwargs cannot set {key!r}; "
                        "use the request fields instead."
                    )
            if media_count:
                template_kwargs["image_prompts"] = ["<|media_pad|>"] * media_count

            tiers = self._kimi_k3_effort_tiers()
            effort = template_kwargs.get("thinking_effort")
            if effort is not None and effort not in tiers.values():
                supported = ", ".join(repr(t) for t in dict.fromkeys(tiers.values()))
                raise ValueError(
                    f"chat_template_kwargs.thinking_effort must be one of "
                    f"{supported}; got {effort!r}."
                )
            if (
                "thinking_effort" not in template_kwargs
                and template_kwargs.get("thinking") is not False
            ):
                effort = kimi_k3_thinking_effort(request.reasoning_effort, tiers)
                if effort is not None:
                    template_kwargs["thinking_effort"] = effort

            effective_tools = self._effective_tools(request)
            # The encoder renders tool_choice="none" with or without tools, so a
            # client's explicit "none" reaches it either way; the default "none"
            # of a request without tools does not.
            passes_tool_choice = (
                request.tool_choice == "required" and effective_tools
            ) or (
                request.tool_choice == "none"
                and (effective_tools or request._tool_choice_explicit)
            )
            if passes_tool_choice:
                template_kwargs.setdefault("tool_choice", request.tool_choice)
            elif (
                isinstance(request.tool_choice, AllowedToolChoice)
                and not request.tool_choice.allowed_tools.tools
            ):
                # The text-only grammar can still admit malformed tool markers.
                template_kwargs.setdefault("tool_choice", "none")
            elif (
                isinstance(request.tool_choice, AllowedToolChoice)
                and request.tool_choice.allowed_tools.mode == "required"
            ):
                template_kwargs.setdefault("tool_choice", "required")
            if request.response_format is not None:
                template_kwargs.setdefault(
                    "response_format",
                    request.response_format.model_dump(
                        exclude_unset=True, by_alias=True
                    ),
                )

            request_tools = (
                [
                    tool.model_dump(exclude_unset=True, by_alias=True)
                    for tool in request.tools
                ]
                if request.tools
                else None
            )
            tokenizer = self.tokenizer_manager.tokenizer
            prompt_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                # A continued message reopens its own channel instead.
                add_generation_prompt=partial is None,
                tools=request_tools,
                return_dict=False,
                **template_kwargs,
            )
            # The template's own generation prefix (the opened think or
            # response channel); empty when a partial message reopens its own.
            request._kimi_k3_generation_prefix_ids = self._kimi_k3_generation_prefix(
                prompt_ids
            )
            if partial is not None:
                prompt_ids = list(prompt_ids)
                # The encoder's own default when the request leaves it unset.
                thinking = bool(template_kwargs.get("thinking", True))
                for text, is_control in kimi_k3_partial_segments(partial, thinking):
                    # Segment by segment, as apply_chat_template encodes them.
                    prompt_ids.extend(
                        tokenizer.encode(text, allow_special_tokens=is_control)
                    )
            return prompt_ids
        return None

    def _decode_response(self, ret_item: dict[str, Any]) -> str | ErrorResponse:
        """Extract text from response."""
        return ret_item["text"]

    def _get_parsed_response_fields(
        self,
        reasoning_text: str | None,
        tool_calls: list[dict] | None,
    ) -> tuple[str | None, list[dict] | None]:
        """Post-process reasoning and tool_calls before building response."""
        return reasoning_text, tool_calls

    def _should_return_input_ids(self, request: ChatCompletionRequest) -> bool:
        """Whether prompt (input) token ids should be returned via sglext."""
        return request.return_input_ids_in_sglext or get_serving().return_input_ids

    def _should_return_output_ids(self, request: ChatCompletionRequest) -> bool:
        """Whether sampled output token ids should be returned via sglext."""
        return request.return_output_ids_in_sglext or get_serving().return_output_ids

    @staticmethod
    def _internal_content_requested(request: ChatCompletionRequest) -> bool:
        """Whether a streaming request asked for choices[].internal_content.

        K3 API extension: every increment frame carries the generated token ids
        behind it and each token's selected logprob.
        """
        return bool(
            request.stream
            and request.stream_options
            and getattr(request.stream_options, "include_internal_content", False)
        )

    def _k3_logprobs_on(self, request: ChatCompletionRequest) -> bool:
        """Whether every K3 content and end frame carries a choices[].logprobs
        object, which is an empty list once the step's entries went out."""
        return self.chat_encoding_spec == "kimi_k3" and bool(request.logprobs)

    def _build_sse(self, **kwargs) -> str:
        """build_sse_content; K3 omits a null logprobs key, others keep null."""
        return build_sse_content(
            omit_null_logprobs=self.chat_encoding_spec == "kimi_k3", **kwargs
        )

    @staticmethod
    def _frame_logprobs(pending: dict | None, *, object_required: bool) -> dict | None:
        """choices[].logprobs for a frame with content: the pending entries, or
        ``{"content": []}`` when ``object_required``; None omits the key."""
        if pending is None and object_required:
            return {"content": []}
        return pending

    @staticmethod
    def _end_frame_logprobs(
        held_logprobs: dict[int, KimiStandardLogprobs] | None, index: int
    ) -> dict | None:
        """choices[].logprobs for a K3 end frame: the entries no earlier frame
        carried (e.g. a stop token whose text was stripped), else an empty
        list. None when logprobs were not requested (or not K3)."""
        if held_logprobs is None:
            return None
        standard = held_logprobs.get(index)
        return {"content": standard.drain() if standard is not None else []}

    @staticmethod
    def _k3_frame(
        token_provenance: KimiTokenProvenance | None,
        standard: KimiStandardLogprobs | None,
        internal: bool,
        source: str,
        **take_kwargs,
    ) -> tuple[list[dict[str, Any]] | None, dict | None]:
        """``(internal_content, choices[].logprobs)`` of a K3 frame built from
        the parser output ``source``.

        The tokens behind ``source`` (token provenance) decide which standard
        entries the frame carries: every entry not sent yet up to the last of
        those positions. Without include_internal_content, a source that cannot
        be mapped to its tokens (e.g. U+FFFD from an incomplete UTF-8 token)
        switches the choice to releasing entries in arrival order, once, with
        a warning; with it, the error propagates as before.
        """
        internal_content = None
        positions = None
        if token_provenance is not None and (
            internal or standard is None or not standard.degraded
        ):
            try:
                internal_content = token_provenance.take(source, **take_kwargs)
                positions = token_provenance.last_positions
            except ValueError as e:
                if internal or standard is None:
                    raise
                standard.degrade(str(e))
        elif token_provenance is None and standard is not None:
            standard.degrade("no K3 token provenance for this choice")
        logprobs = None
        if standard is not None:
            logprobs = {
                "content": standard.claim(None if standard.degraded else positions)
            }
        return (internal_content if internal else None), logprobs

    def _continuous_usage_cached_details(
        self, content: dict[str, Any]
    ) -> PromptTokensDetails | None:
        if not get_serving().enable_cache_report:
            return None
        return PromptTokensDetails(
            cached_tokens=content["meta_info"].get("cached_tokens", 0)
        )

    @staticmethod
    def _k3_prompt_choices(started: Dict[int, bool], n: int) -> Dict[int, int]:
        """For each prompt's first choice index, the choice whose prompt-side
        usage reports the prompt: one that started generating, so the stub
        leaves the input whichever choice index started."""
        firsts = {index - index % n for index in started}
        return {
            first: next((i for i in range(first, first + n) if started.get(i)), first)
            for first in firsts
        }

    def _k3_stub_tokens(self, request: ChatCompletionRequest) -> int:
        """The generation stub the K3 template added: none for raw input_ids,
        and none for a continued message, which reopens its channel in the
        prompt instead (Moonshot reports that as input)."""
        if (
            request.input_ids is not None
            or kimi_k3_partial_message(request) is not None
        ):
            return 0
        return self._KIMI_K3_GENERATION_STUB_TOKENS

    @staticmethod
    def _k3_generation_started(completion_tokens: int, finish_reason: Any) -> bool:
        """Whether generation started, so the K3 stub moves to output: some
        output, or a stop sequence excluded at the first output token."""
        return completion_tokens > 0 or (
            isinstance(finish_reason, dict) and bool(finish_reason.get("stop_excluded"))
        )

    def _reported_prompt_tokens(
        self, meta_info: dict[str, Any], *, generation_stub_tokens: int = 3
    ) -> int:
        prompt_tokens = meta_info.get("prompt_tokens", 0)
        if (
            self.chat_encoding_spec == "kimi_k3"
            and generation_stub_tokens
            and self._k3_generation_started(
                meta_info.get("completion_tokens", 0), meta_info.get("finish_reason")
            )
        ):
            # Transfer the stub only after generation starts; raw input_ids do
            # not imply that the chat template added a K3 generation stub.
            prompt_tokens = max(0, prompt_tokens - generation_stub_tokens)
        return prompt_tokens

    def _reported_cache_usage(
        self, meta_info: dict[str, Any], *, generation_stub_tokens: int = 3
    ) -> CacheUsage | None:
        cache_usage = meta_info.get("cache_usage")
        if cache_usage is None:
            return None
        snapshot = CacheUsage.model_validate(cache_usage)
        if self.chat_encoding_spec != "kimi_k3":
            return snapshot
        prompt_tokens = self._reported_prompt_tokens(
            meta_info, generation_stub_tokens=generation_stub_tokens
        )
        # Reads cover the cached prefix; writes cover the following suffix.
        # Exclude the generation stub from reporting without changing the
        # engine/Redis snapshot or shifting a partial hit's read/write boundary.
        read_tokens = min(snapshot.read_tokens, prompt_tokens)
        return snapshot.model_copy(
            update={
                "read_tokens": read_tokens,
                "write_tokens": min(snapshot.write_tokens, prompt_tokens - read_tokens),
            }
        )

    def _cache_request_params(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> dict[str, Any]:
        # The gateway sends the same options to both PD workers. Only decode
        # accounts the request; prefill accepts and ignores these options.
        if get_disagg().disaggregation_mode == "prefill":
            return {}
        # Requests without a gateway identity keep the original API behavior,
        # including usage fields and response headers, without a cache snapshot.
        if request.cache_user_id is None:
            return {}
        if not getattr(get_serving(), "enable_cache_accounting", False):
            if (
                request.prompt_cache_options is None
                or request.prompt_cache_options.mode == "explicit"
            ):
                return {}
            raise ValueError("Cache accounting is not enabled on this server.")
        # The gateway supplies its authenticated user's identity independently
        # of optional engine API authentication. Hash it before dispatch; never
        # use one shared gateway credential as all users' cache identity.
        cache_user_id = (
            "cache-user-id:" + sha256(request.cache_user_id.encode("utf-8")).hexdigest()
        )
        # TokenizerManager decides which shapes can use Redis accounting for
        # identified users.
        return {
            "cache_user_id": cache_user_id,
            "cache_required": (
                request.prompt_cache_options is not None
                and request.prompt_cache_options.mode == "implicit"
            ),
            "cache_mode": (
                request.prompt_cache_options.mode
                if request.prompt_cache_options is not None
                else "implicit"
            ),
            "cache_ttl_seconds": (
                3600
                if request.prompt_cache_options is not None
                and request.prompt_cache_options.ttl == "1h"
                else 300
            ),
        }

    @staticmethod
    def _sort_tool_message_run(
        run: list[dict[str, Any]],
        tool_calls: list[dict[str, Any]],
        *,
        sort_text_runs: bool = False,
    ) -> list[dict[str, Any]]:
        """Order a tool-message run by tool_call position.

        Templates that associate results by tool_call_id render the run in
        tool_calls order; sorting the run upfront keeps extraction order and
        placeholder order the same. Runs the template itself would refuse to
        associate (missing/duplicate/unknown ids) are left untouched, as are
        text-only runs, whose order text-only templates may rely on, unless
        sort_text_runs is set for a template that pairs results by position.
        """
        if len(run) < 2:
            return run
        call_ids = [tc.get("id") for tc in tool_calls]
        if any(call_id is None for call_id in call_ids) or len(set(call_ids)) != len(
            call_ids
        ):
            return run
        result_ids = [message.get("tool_call_id") for message in run]
        if any(result_id not in call_ids for result_id in result_ids) or len(
            set(result_ids)
        ) != len(result_ids):
            return run
        has_media = any(
            isinstance(message.get("content"), list)
            and any(
                isinstance(part, dict) and part.get("type") in MEDIA_URL_PART_TYPES
                for part in message["content"]
            )
            for message in run
        )
        if not has_media and not sort_text_runs:
            return run
        position = {call_id: index for index, call_id in enumerate(call_ids)}
        return sorted(run, key=lambda message: position[message["tool_call_id"]])

    @classmethod
    def _canonicalize_tool_message_order(
        cls, messages: list[dict[str, Any]], *, sort_text_runs: bool = False
    ) -> list[dict[str, Any]]:
        canonical = []
        index = 0
        while index < len(messages):
            message = messages[index]
            canonical.append(message)
            index += 1
            tool_calls = message.get("tool_calls") or []
            if message.get("role") != "assistant" or not tool_calls:
                continue
            run = []
            while index < len(messages) and messages[index].get("role") in (
                "tool",
                "function",
            ):
                run.append(messages[index])
                index += 1
            canonical.extend(
                cls._sort_tool_message_run(
                    run, tool_calls, sort_text_runs=sort_text_runs
                )
            )
        return canonical

    async def _generate_stream_content(
        self,
        content: dict[str, Any],
        index: int,
        request: ChatCompletionRequest,
        created: int,
        stream_offsets: dict[int, int],
        reasoning_parser_dict: dict,
        parser_dict: dict,
        has_tool_calls: dict[int, bool],
        choice_logprobs: dict | None,
        finish_reason_type: str | None,
        continuous_usage_stats: bool,
        prompt_tokens: dict[int, int],
        reasoning_tokens: dict[int, int],
        completion_tokens: dict[int, int],
        internal_token_ids: list[int] | None = None,
        internal_token_logprobs: list[float] | None = None,
        token_provenance: KimiTokenProvenance | None = None,
        held_logprobs: dict[int, KimiStandardLogprobs] | None = None,
        internal_token_start: int | None = None,
    ) -> AsyncGenerator[str, None]:
        """Generate SSE chunks for streaming content.

        ``held_logprobs`` (K3 with logprobs=true) holds per choice the
        choices[].logprobs entries no frame carried yet. Each frame with
        content carries the entries up to its last generated token (see
        _k3_frame), never a logprobs-only frame; whatever is left at the end
        goes on the end frame.
        """
        encoding_output = self._encoding_output()
        if encoding_output is not None:
            usage = None
            if continuous_usage_stats:
                usage = UsageProcessor.calculate_token_usage(
                    prompt_tokens=self._reported_prompt_tokens(content["meta_info"]),
                    reasoning_tokens=content["meta_info"].get("reasoning_tokens", 0),
                    completion_tokens=content["meta_info"].get("completion_tokens", 0),
                    cached_tokens=self._continuous_usage_cached_details(content),
                    cache_usage=content["meta_info"].get("cache_usage"),
                ).model_dump()
            for chunk in encoding_output.stream_chat_chunks(
                content=content,
                index=index,
                request=request,
                created=created,
                parser_dict=parser_dict,
                has_tool_calls=has_tool_calls,
                choice_logprobs=choice_logprobs,
                finish_reason_type=finish_reason_type,
                usage=usage,
            ):
                yield chunk
            return

        offset = stream_offsets.get(index, 0)
        if get_serving().incremental_streaming_output:
            delta = content["text"]
        else:
            delta = content["text"][offset:]
            stream_offsets[index] = len(content["text"])

        # Attach logprobs to the first chunk emitted this step (reasoning,
        # tool-call, or content) so they aren't dropped when a parser is active
        # nor duplicated across chunks; flush any leftover at the end.
        k3_logprobs = self._k3_logprobs_on(request)
        remaining_logprobs = choice_logprobs
        # K3: frames take their internal_content and standard entries from the
        # token provenance; choice_logprobs is None (entries are in standard).
        standard = held_logprobs.get(index) if held_logprobs is not None else None
        k3_frames = token_provenance is not None or standard is not None
        internal_on = self._internal_content_requested(request)

        event_internal = (
            [
                {
                    "token_ids": internal_token_ids,
                    "logprobs": (
                        internal_token_logprobs
                        if internal_token_logprobs is not None
                        and len(internal_token_logprobs) == len(internal_token_ids)
                        else [MISSING_LOGPROB] * len(internal_token_ids)
                    ),
                    **(
                        {
                            "token_positions": list(
                                range(
                                    internal_token_start,
                                    internal_token_start + len(internal_token_ids),
                                )
                            )
                        }
                        if internal_token_start is not None
                        else {}
                    ),
                }
            ]
            if internal_token_ids
            else None
        )
        replay_chars = 0

        # Handle reasoning content
        if self.reasoning_parser and request.separate_reasoning:
            reasoning_text, delta = self._process_reasoning_stream(
                index,
                delta,
                reasoning_parser_dict,
                content,
                request,
                finish_reason_type,
            )
            if token_provenance is not None:
                replay_chars = getattr(
                    reasoning_parser_dict[index].detector, "replayed_reasoning_chars", 0
                )
            if reasoning_text:
                usage = None
                if continuous_usage_stats:
                    usage = UsageProcessor.calculate_token_usage(
                        prompt_tokens=prompt_tokens.get(index, 0),
                        reasoning_tokens=reasoning_tokens.get(index, 0),
                        completion_tokens=completion_tokens.get(index, 0),
                        cached_tokens=self._continuous_usage_cached_details(content),
                        cache_usage=content["meta_info"].get("cache_usage"),
                    ).model_dump()

                if k3_frames:
                    frame_internal, frame_logprobs = self._k3_frame(
                        token_provenance,
                        standard,
                        internal_on,
                        reasoning_text,
                        text=True,
                        reasoning=True,
                    )
                else:
                    frame_internal = event_internal
                    frame_logprobs = self._frame_logprobs(
                        remaining_logprobs, object_required=k3_logprobs
                    )
                yield self._build_sse(
                    chunk_id=self._wire_id(request, content["meta_info"]["id"]),
                    created=created,
                    model=request.model,
                    index=index,
                    reasoning_content=reasoning_text,
                    logprobs=frame_logprobs,
                    usage=usage,
                    internal_content=frame_internal,
                )
                remaining_logprobs = None

            # Emit one standalone
            # reasoning_content="" frame as the end-of-thinking boundary, after
            # the last non-empty reasoning delta and before the first content
            # delta. Per-index state lives on the parser wrapper:
            # _k3_reasoning_seen / _k3_boundary_sent. Fires once the detector
            # has left the think channel (or the stream is finishing).
            if self.chat_encoding_spec == "kimi_k3":
                parser = reasoning_parser_dict.get(index)
                if parser is not None:
                    if reasoning_text:
                        parser._k3_reasoning_seen = True
                    reasoning_over = not getattr(
                        parser.detector, "_in_reasoning", False
                    ) or (
                        finish_reason_type is not None and finish_reason_type != "abort"
                    )
                    if (
                        getattr(parser, "_k3_reasoning_seen", False)
                        and not getattr(parser, "_k3_boundary_sent", False)
                        and reasoning_over
                    ):
                        parser._k3_boundary_sent = True
                        yield self._build_sse(
                            chunk_id=self._wire_id(request, content["meta_info"]["id"]),
                            created=created,
                            model=request.model,
                            index=index,
                            reasoning_content="",
                        )

        # Handle tool calls
        if self._tool_call_parsing_active(request) and not self._answer_started(
            reasoning_parser_dict.get(index)
        ):
            async for chunk in self._process_tool_call_stream(
                index,
                delta,
                parser_dict,
                content,
                request,
                has_tool_calls,
                created=created,
                continuous_usage_stats=continuous_usage_stats,
                flush=finish_reason_type is not None and finish_reason_type != "abort",
                internal_content=event_internal,
                token_provenance=token_provenance,
                replay_chars=replay_chars,
                logprobs=remaining_logprobs,
                logprobs_object_required=k3_logprobs,
                standard_logprobs=standard,
                internal_requested=internal_on,
            ):
                if chunk:
                    # The first frame it yields carries the logprobs.
                    remaining_logprobs = None
                    yield chunk

            # Send any remaining tool call arguments when generation finishes
            if finish_reason_type is not None and index in parser_dict:
                parser = parser_dict[index]
                remaining_chunk = self._check_for_unstreamed_tool_args(
                    parser,
                    content,
                    request,
                    index,
                    created=created,
                    internal_content=event_internal,
                    logprobs=(
                        self._frame_logprobs(remaining_logprobs, object_required=True)
                        if k3_logprobs
                        else None
                    ),
                )
                if remaining_chunk:
                    if token_provenance and internal_on:
                        raise ValueError("K3 tool flush has no token provenance")
                    if k3_logprobs:
                        remaining_logprobs = None
                    yield remaining_chunk

        else:
            # Regular content
            if delta:
                usage = None
                if continuous_usage_stats:
                    usage = UsageProcessor.calculate_token_usage(
                        prompt_tokens=prompt_tokens.get(index, 0),
                        reasoning_tokens=reasoning_tokens.get(index, 0),
                        completion_tokens=completion_tokens.get(index, 0),
                        cached_tokens=self._continuous_usage_cached_details(content),
                        cache_usage=content["meta_info"].get("cache_usage"),
                    ).model_dump()

                if k3_frames:
                    frame_internal, frame_logprobs = self._k3_frame(
                        token_provenance,
                        standard,
                        internal_on,
                        delta,
                        text=True,
                        replay_chars=replay_chars,
                    )
                else:
                    frame_internal = event_internal
                    frame_logprobs = self._frame_logprobs(
                        remaining_logprobs, object_required=k3_logprobs
                    )
                yield self._build_sse(
                    chunk_id=self._wire_id(request, content["meta_info"]["id"]),
                    created=created,
                    model=request.model,
                    index=index,
                    content=delta,
                    logprobs=frame_logprobs,
                    usage=usage,
                    internal_content=frame_internal,
                )
                remaining_logprobs = None

        # Flush logprobs still unattached this step — only when a parser is
        # active, since _process_tool_call_stream may consume the delta and emit
        # no content chunk. On the plain path an empty-delta step has no chunk
        # to attach to either way, and a standalone empty-delta logprobs chunk
        # is not a shape clients expect.
        if remaining_logprobs is not None and held_logprobs is not None:
            # K3: choice_logprobs is always None (entries go to standard).
            raise ValueError("K3 logprobs bypassed their per-choice allocator")
        elif remaining_logprobs is not None and (
            self.reasoning_parser or self.tool_call_parser
        ):
            usage = None
            if continuous_usage_stats:
                usage = UsageProcessor.calculate_token_usage(
                    prompt_tokens=prompt_tokens.get(index, 0),
                    reasoning_tokens=reasoning_tokens.get(index, 0),
                    completion_tokens=completion_tokens.get(index, 0),
                    cached_tokens=self._continuous_usage_cached_details(content),
                    cache_usage=content["meta_info"].get("cache_usage"),
                ).model_dump()

            yield self._build_sse(
                chunk_id=self._wire_id(request, content["meta_info"]["id"]),
                created=created,
                model=request.model,
                index=index,
                logprobs=remaining_logprobs,
                usage=usage,
            )

    def _tool_call_parsing_active(self, request: ChatCompletionRequest) -> bool:
        """Whether this request's output runs through the tool-call parser.

        The reasoning parser is told the same thing, so channel-framed formats
        keep their framing intact exactly when a tool-call parser consumes it.
        """
        if not self.tool_call_parser or request._response_parser_json_response_format:
            return False
        if not self._effective_tools(request):
            # With no tools declared, tool_choice only holds its default and limits nothing.
            detector = FunctionCallParser.ToolCallParserEnum[self.tool_call_parser]
            return detector.parses_without_tools()
        return request.tool_choice != "none"

    @staticmethod
    def _answer_started(reasoning_parser: ReasoningParser | None) -> bool:
        """Whether the output opened the answer that the template's grammar
        admits instead of calls, after which no text is a call."""
        return reasoning_parser is not None and (
            isinstance(reasoning_parser.detector, ResponseTemplateReasoningDetector)
            and reasoning_parser.detector.answer_started
        )

    def _validate_request(
        self,
        request: ChatCompletionRequest,
        *,
        validate_max_output_tokens: bool = True,
    ) -> str | None:
        """Validate that the input is valid."""
        if not request.messages:
            return "Messages cannot be empty."

        if (
            request.chat_template_kwargs
            and "chat_template" in request.chat_template_kwargs
            and not get_serving().trust_request_chat_template
        ):
            return (
                "Request-supplied chat_template is not allowed. Start the server "
                "with --trust-request-chat-template to permit it."
            )

        if request.return_sampling_mask and not request.return_meta_info:
            return "return_sampling_mask requires return_meta_info=true."

        if self.is_minimax_m3:
            m3_error = _validate_minimax_m3_request(request)
            if m3_error:
                return m3_error
        if self.chat_encoding_spec == "kimi_k3":
            k3_error = _validate_kimi_k3_message_tools(request)
            if k3_error:
                return k3_error
        if request.return_flat_raw_output_top_logprobs and not request.return_meta_info:
            return "return_flat_raw_output_top_logprobs requires return_meta_info=true."

        media_error = self._validate_media_content(request)
        if media_error:
            return media_error

        if self.chat_encoding_spec == "kimi_k3":
            # thinking stays a plain dict on the request (other models' templates
            # read it as one); the K3 surface enforces the K3 shape.
            if isinstance(request.thinking, dict):
                try:
                    ThinkingParam.model_validate(request.thinking)
                except ValidationError as exc:
                    return f"invalid thinking: {exc}"
            try:
                kimi_k3_thinking_effort(
                    request.reasoning_effort, self._kimi_k3_effort_tiers()
                )
            except ValueError as exc:
                return str(exc)

        effective_tools = self._effective_tools(request)
        has_message_tools = any(
            isinstance(message, ChatCompletionMessageGenericParam)
            and message.role in ("root", "system", "developer")
            and message.tools
            for message in request.messages
        )
        if (
            isinstance(request.tool_choice, str)
            and request.tool_choice.lower() == "required"
            and not effective_tools
        ):
            return "Tools cannot be empty if tool choice is set to required."

        if isinstance(request.tool_choice, ToolChoice):
            if not effective_tools:
                return "Tools cannot be empty if tool choice is set to a specific tool."
            tool_name = request.tool_choice.function.name
            tool_exists = any(
                tool.function.name == tool_name for tool in effective_tools
            )
            if not tool_exists:
                return f"Tool '{tool_name}' not found in tools list."

        if isinstance(request.tool_choice, AllowedToolChoice):
            if self.tool_call_parser != "kimi_k3":
                return "allowed_tools requires the Kimi K3 tool parser."
            allowed_tools = request.tool_choice.allowed_tools
            declared_names = {
                tool.function.name
                for tool in effective_tools
                if tool.type == "function"
            }
            for tool in allowed_tools.tools:
                if tool.function.name not in declared_names:
                    return f"allowed_tools references undeclared function {tool.function.name!r}."

        if has_message_tools:
            names = [tool.function.name for tool in effective_tools]
            if len(names) != len(set(names)):
                return "Tool names must be unique across request and message tools."

        # Validate tool definitions on the event loop (chat, Anthropic, tokenize);
        # Kimi K3 leaves the unmodified schema to Walle, as the official API does.
        if not self._resolves_kimi_k3_tool_schemas():
            started = monotonic_time()
            error_msg, python_fallbacks = self._validate_tool_schemas(effective_tools)
            warn_if_slow_preprocessing(
                "tool schema validation on the event loop",
                monotonic_time() - started,
                request,
                tools=len(effective_tools),
                python_fallbacks=python_fallbacks,
            )
            if error_msg:
                return error_msg

        max_output_tokens = request.max_completion_tokens or request.max_tokens
        server_context_length = get_model().context_length
        if (
            validate_max_output_tokens
            and max_output_tokens
            and server_context_length
            and max_output_tokens > server_context_length
        ) and not (
            get_serving().allow_auto_truncate or get_serving().clamp_max_new_tokens
        ):
            return (
                f"max_completion_tokens is too large: {max_output_tokens}."
                f"This model supports at most {server_context_length} completion tokens."
            )

        if request.response_format and request.response_format.type == "json_schema":
            schema = getattr(request.response_format.json_schema, "schema_", None)
            if schema is None:
                return "schema_ is required for json_schema response format request."

        return None

    async def _validate_request_async(
        self, request: ChatCompletionRequest
    ) -> Optional[str]:
        return await self._resolve_kimi_k3_tool_schemas(request)

    async def _resolve_kimi_k3_tool_schemas(
        self, request: ChatCompletionRequest
    ) -> Optional[str]:
        if not self._resolves_kimi_k3_tool_schemas():
            return None
        with _walle_http_errors():
            canonical, error = await resolve_kimi_k3_tool_schemas(
                tools=self._effective_tools(request),
            )
            if error is not None:
                return error
            request._kimi_k3_canonical_parameters = canonical

            response_format = request.response_format
            if (
                response_format is not None
                and response_format.type == "json_schema"
                and response_format.json_schema is not None
                and isinstance(response_format.json_schema.schema_, dict)
            ):
                (
                    canonical_response,
                    response_error,
                ) = await resolve_kimi_k3_response_schema(
                    schema=response_format.json_schema.schema_,
                    strict=response_format.json_schema.strict,
                )
                if response_error is not None:
                    return response_error
                request._kimi_k3_canonical_response_schema = canonical_response
        return None

    def _kimi_k3_constraint_tools(
        self, *, request: ChatCompletionRequest, tools: list[Tool]
    ) -> list[Tool]:
        # Another tool parser's grammar (or K3 with Walle disabled) keeps the raw schema.
        if (
            self.tool_call_parser != "kimi_k3"
            or not self._resolves_kimi_k3_tool_schemas()
        ):
            return tools
        canonical = request._kimi_k3_canonical_parameters
        if canonical is None or len(canonical) != len(tools):
            canonical = [None] * len(tools)
        missing = [
            tool.function.name
            for tool, parameters in zip(tools, canonical)
            if parameters is None and needs_canonical_parameters(tool)
        ]
        if missing:
            # Constraining the raw schema would serve what walle rejects.
            raise KimiK3ToolSchemaInternalError(
                f"Kimi K3 strict tools {missing} reached the tool grammar without "
                "canonical parameters; the entry point must await "
                "_resolve_kimi_k3_tool_schemas first."
            )
        # The prompt still consumes the original tools in declaration order.
        return [
            (
                tool
                if parameters is None
                else tool.model_copy(
                    update={
                        "function": tool.function.model_copy(
                            update={"parameters": parameters}
                        )
                    }
                )
            )
            for tool, parameters in zip(tools, canonical)
        ]

    @staticmethod
    def _validate_tool_schemas(tools: List[Tool]) -> tuple[Optional[str], int]:
        """The first parameters schema error, if any, and Python fallbacks."""
        python_fallbacks = 0
        for i, tool in enumerate(tools):
            if tool.function.parameters is None:
                continue
            try:
                # Rewrite DB/ORM-style aliases (e.g. "varchar", "enum", "int")
                # to standard JSON Schema types before validation. RecursionError
                # guards against hand-crafted cyclic schemas so the request gets
                # a 400 instead of crashing into a 500.
                normalize_json_schema_types(tool.function.parameters)
                # Identifier keywords are checked for URI form by the 2020-12
                # metaschema but constrain no instance, so a draft-07-style
                # `$id: "#name"` would 400 a schema this stack renders and
                # constrains correctly. Validate without them.
                # Count before checking so Python errors are included as well.
                # A Rust success returns False and removes the provisional count.
                python_fallbacks += 1
                if not check_tool_parameters_schema(
                    without_schema_identifiers(tool.function.parameters)
                ):
                    python_fallbacks -= 1
            except SchemaError as e:
                return (
                    f"Tool {i} function has invalid 'parameters' schema: {str(e)}",
                    python_fallbacks,
                )
            except RecursionError:
                return (
                    f"Tool {i} function 'parameters' schema is too deeply nested "
                    "or contains a cycle.",
                    python_fallbacks,
                )
        return None, python_fallbacks

    def _validate_media_content(self, request: ChatCompletionRequest) -> str | None:
        if self.tokenizer_manager.model_config.is_multimodal:
            return None

        media_type = next(
            (
                part.type
                for message in request.messages
                if isinstance(message.content, list)
                for part in message.content
                if part.type in _MEDIA_CONTENT_PART_TYPES
            ),
            None,
        )
        if media_type is None:
            return None

        return (
            "Model only supports text input; "
            f"received unsupported content type '{media_type}'."
        )

    def _engine_prompt(
        self, processed_messages: MessageProcessingResult, is_multimodal: bool
    ) -> tuple[str, Any]:
        """Standard VLMs render a text prompt (with placeholder strings) for
        the MM processor to tokenize. Token-first encoders instead produce
        pre-rendered input_ids with single placeholder ids and leave the text
        empty; pass those through rather than re-tokenizing an empty prompt.
        """
        # A lossy text round-trip makes the rendered prompt unusable, so send the
        # ids instead. Only when nothing needs placeholder expansion: with media
        # attached the MM processor still has to tokenize the text itself.
        prefers_prompt_ids = (
            self._prompt_text_round_trip_is_lossy
            and isinstance(processed_messages.prompt_ids, list)
            and processed_messages.prompt_ids
            and not (
                processed_messages.image_data
                or processed_messages.video_data
                or processed_messages.audio_data
            )
        )
        if (
            is_multimodal
            and not chat_encoding.spec_renders_prompt_ids(self.chat_encoding_spec)
            and not prefers_prompt_ids
        ):
            return "text", processed_messages.prompt
        if isinstance(processed_messages.prompt_ids, str):
            return "text", processed_messages.prompt_ids
        return "input_ids", processed_messages.prompt_ids

    def _can_reuse_text_only_prompt_ids(
        self, processed_messages: MessageProcessingResult, is_multimodal: bool
    ) -> bool:
        # Moss-VL invokes its processor for text-only requests, and that processor
        # requires the rendered text rather than pre-tokenized ids.
        is_moss_vl = (
            "MossVLForConditionalGeneration"
            in self.tokenizer_manager.model_config.hf_config.architectures
        )
        return (
            is_multimodal
            and not is_moss_vl
            and self.chat_encoding_spec is None
            and self.template_manager.chat_template_name is None
            and not self._prompt_text_round_trip_is_lossy
            and not self._tokenizer_auto_adds_specials
            and isinstance(processed_messages.prompt_ids, list)
            and bool(processed_messages.prompt_ids)
            and not processed_messages.image_data
            and not processed_messages.video_data
            and not processed_messages.audio_data
            and not processed_messages.modalities
        )

    def _convert_to_internal_request(
        self,
        request: ChatCompletionRequest,
        raw_request: Request = None,
    ) -> tuple[GenerateReqInput, ChatCompletionRequest]:
        cache_params = self._cache_request_params(request)
        # Header-based opt-in (same rationale as request_headers.py).
        if raw_request is not None and not request.return_input_ids_in_sglext:
            if raw_request.headers.get("x-sglext-return-input-ids") == "1":
                request.return_input_ids_in_sglext = True

        if raw_request is not None and not request.return_output_ids_in_sglext:
            if raw_request.headers.get("x-sglext-return-output-ids") == "1":
                request.return_output_ids_in_sglext = True

        reasoning_effort = None
        if not uses_hunyuan_reasoning_effort(
            self.reasoning_parser, self.template_manager.reasoning_config
        ):
            reasoning_effort = (
                request.chat_template_kwargs.pop("reasoning_effort", None)
                if request.chat_template_kwargs
                else None
            )

        if self.is_gpt_oss and reasoning_effort == "none":
            raise ValueError(
                f"Harmony does not support reasoning effort {reasoning_effort}"
            )

        if reasoning_effort is not None:
            request.reasoning_effort = reasoning_effort

        if request.stream:
            if request.return_prompt_token_ids:
                raise ValueError(
                    "return_prompt_token_ids is not supported with streaming. "
                    "Please set stream=false when using return_prompt_token_ids=true."
                )
            if request.return_token_ids:
                raise ValueError(
                    "return_token_ids is not supported with streaming on "
                    "/v1/chat/completions. Please set stream=false when using "
                    "return_token_ids=true."
                )
            if request.return_meta_info:
                raise ValueError(
                    "return_meta_info is not supported with streaming. "
                    "Please set stream=false when using return_meta_info=true."
                )

        is_multimodal = self.tokenizer_manager.model_config.is_multimodal

        # Process messages and apply chat template
        processed_messages = self._process_messages(request, is_multimodal)
        # Build sampling parameters
        sampling_params = request.to_sampling_params(
            stop=processed_messages.stop,
            model_generation_config=self.default_sampling_params,
            tool_call_constraint=processed_messages.tool_call_constraint,
            renderer_handles_response_format=self.chat_encoding_spec == "kimi_k3",
        )
        if self.chat_encoding_spec == "kimi_k3":
            continuing_answer = _kimi_k3_partial_opens_response(request)
            self._stop_kimi_k3_reasoning_without_thinking(
                sampling_params,
                request.chat_template_kwargs,
                continuing_answer=continuing_answer,
            )
            self._ban_kimi_k3_think_channel_without_thinking(
                sampling_params,
                request.chat_template_kwargs,
                continuing_answer=continuing_answer,
            )
            response_format = request.response_format
            require_canonical_schema = (
                self._resolves_kimi_k3_tool_schemas()
                and response_format is not None
                and response_format.type == "json_schema"
                and response_format.json_schema is not None
                and response_format.json_schema.strict is not False
            )
            self._frame_kimi_k3_json_response(
                sampling_params,
                processed_messages.tool_call_constraint,
                processed_messages.require_reasoning,
                answer_prefilled=kimi_k3_partial_answer_prefilled(request),
                canonical_schema=request._kimi_k3_canonical_response_schema,
                require_canonical_schema=require_canonical_schema,
            )
            tool_call_parsing_active = self._tool_call_parsing_active(request)
            self._stop_kimi_k3_undeclared_tool_calls(
                sampling_params=sampling_params,
                tool_call_parsing_active=tool_call_parsing_active,
            )
            self._keep_kimi_k3_tool_calls_from_client_stops(
                sampling_params=sampling_params,
                tool_call_parsing_active=tool_call_parsing_active,
                server_stop=processed_messages.server_stop,
            )
        set_request_reasoning_end_token_ids(
            sampling_params, processed_messages.reasoning_end_token_ids
        )

        # Handle single vs multiple requests
        resume = request.migration_resume
        if resume is not None:
            self._validate_migration_resume(request, processed_messages)
            # The rendered prompt is not used; rendering still settles the
            # stops and parser configuration exactly as for the original request.
            prompt_kwargs = {"input_ids": chat_migration.resume_input_ids(resume)}
        elif request.input_ids is not None or self._can_reuse_text_only_prompt_ids(
            processed_messages, is_multimodal
        ):
            prompt_kwargs = {"input_ids": processed_messages.prompt_ids}
        else:
            prompt_key, prompt_value = self._engine_prompt(
                processed_messages, is_multimodal
            )
            prompt_kwargs = {prompt_key: prompt_value}

        # Extract custom labels from raw request headers
        custom_labels = self.extract_custom_labels(raw_request)

        # Extract routed_dp_rank from header (has higher priority than body)
        effective_routed_dp_rank = self.extract_routed_dp_rank_from_header(
            raw_request, request.routed_dp_rank
        )

        # Resolve LoRA adapter from model parameter or explicit lora_path
        lora_path = self._resolve_lora_path(request.model, request.lora_path)
        img_max_dynamic_patch, vid_max_dynamic_patch = _extract_max_dynamic_patch(
            request
        )
        # internal_content needs each generated token's selected logprob even
        # when the client did not ask for logprobs. Emitting choices[].logprobs
        # stays gated on request.logprobs, so such a request computes only the
        # selected logprob: no top-k and no per-token text.
        internal_logprobs_only = (
            self._internal_content_requested(request) and not request.logprobs
        )
        adapted_request = GenerateReqInput(
            **prompt_kwargs,
            **cache_params,
            image_data=processed_messages.image_data,
            video_data=processed_messages.video_data,
            audio_data=processed_messages.audio_data,
            sampling_params=sampling_params,
            return_logprob=request.logprobs or internal_logprobs_only,
            logprob_start_len=-1,
            top_logprobs_num=(
                0 if internal_logprobs_only else (request.top_logprobs or 0)
            ),
            return_sampling_mask=request.return_sampling_mask,
            sampling_logprobs_mode=request.sampling_logprobs_mode,
            stream=request.stream,
            return_text_in_logprobs=not internal_logprobs_only,
            return_flat_raw_output_top_logprobs=request.return_flat_raw_output_top_logprobs,
            # GenerateReqInput rejects b64 without a flat flag; chat has only the output one
            return_flat_raw_top_logprobs_b64=(
                request.return_flat_raw_output_top_logprobs
                and request.return_flat_raw_top_logprobs_b64
            ),
            modalities=processed_messages.modalities,
            lora_path=lora_path,
            bootstrap_host=request.bootstrap_host,
            bootstrap_port=request.bootstrap_port,
            bootstrap_room=request.bootstrap_room,
            routed_dp_rank=effective_routed_dp_rank,
            disagg_prefill_dp_rank=request.disagg_prefill_dp_rank,
            return_hidden_states=request.return_hidden_states,
            return_routed_experts=request.return_routed_experts,
            routed_experts_start_len=request.routed_experts_start_len,
            rid=request.rid,
            session_id=request.session_id,
            extra_key=request.extra_key,
            cache_salt=request.cache_salt,
            require_reasoning=self._engine_require_reasoning(
                request, processed_messages
            ),
            allow_migration=self._allows_migration(request),
            priority=request.priority,
            routing_key=self.extract_routing_key(raw_request),
            custom_labels=custom_labels,
            custom_logit_processor=request.custom_logit_processor,
            images_config=getattr(request, "images_config", None),
            video_config=_build_video_config(request),
            mm_processor_kwargs=request.mm_processor_kwargs,
            image_max_dynamic_patch=img_max_dynamic_patch,
            video_max_dynamic_patch=vid_max_dynamic_patch,
            max_dynamic_patch=getattr(request, "max_dynamic_patch", None),
            use_audio_in_video=getattr(request, "use_audio_in_video", False),
            return_prompt_token_ids=(
                request.return_prompt_token_ids
                or request.return_token_ids
                or self._should_return_input_ids(request)
            ),
        )
        if (
            raw_request is not None
            and envs.SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES.get()
        ):
            apply_header_overrides(adapted_request, raw_request.headers)

        if processed_messages.uses_response_template:
            self._set_response_parser_context(
                request,
                adapted_request,
                tool_call_constraint=processed_messages.tool_call_constraint,
                tools=(
                    self._effective_tools(request)
                    if self._tool_call_parsing_active(request)
                    else []
                ),
                template_tool_call_grammar=processed_messages.template_tool_call_grammar,
                message_start_tool_call_constraint=(
                    processed_messages.message_start_tool_call_constraint
                ),
                prompt_ids=resume.origin_input_ids if resume is not None else None,
            )
        return adapted_request, request

    def _allows_migration(self, request: ChatCompletionRequest) -> bool:
        """Whether a hand-off of this request can be turned into one event the
        router resumes from; an encoding adapter owns its own stream framing."""
        return (
            request.allow_migration
            and request.n == 1
            and self._encoding_output() is None
        )

    def _validate_migration_resume(
        self,
        request: ChatCompletionRequest,
        processed_messages: MessageProcessingResult,
    ) -> None:
        if request.n != 1:
            raise ValueError("migration_resume requires n=1")
        if request.input_ids is not None:
            raise ValueError("migration_resume cannot be combined with input_ids")
        if self._encoding_output() is not None:
            raise ValueError(
                f"migration_resume is not supported with the "
                f"{self.chat_encoding_spec} chat encoding"
            )
        if (
            processed_messages.image_data
            or processed_messages.video_data
            or processed_messages.audio_data
        ):
            raise ValueError("migration_resume is not supported with media input")

    def _engine_require_reasoning(
        self,
        request: ChatCompletionRequest,
        processed_messages: MessageProcessingResult,
    ) -> bool:
        """require_reasoning for the engine. A resumed request whose earlier
        output already closed the reasoning is past it: the engine would
        otherwise wait for a second terminator before honouring stops."""
        resume = request.migration_resume
        if not processed_messages.require_reasoning or resume is None:
            return processed_messages.require_reasoning
        think_end_ids = processed_messages.reasoning_end_token_ids
        if think_end_ids is None and self._reasoning_detector is not None:
            think_end_ids = self._reasoning_detector.get_think_end_token_ids(
                self.tokenizer_manager.tokenizer
            )
        return not chat_migration.contains_token_sequence(
            resume.output_ids, think_end_ids or []
        )

    def _migration_decode(
        self, request: ChatCompletionRequest
    ) -> chat_migration.Decode:
        """Decode ids with this request's detokenization settings."""
        tokenizer = self.tokenizer_manager.tokenizer
        skip_special_tokens = request.skip_special_tokens
        spaces_between_special_tokens = (request.chat_template_kwargs or {}).get(
            "spaces_between_special_tokens", True
        )
        return lambda ids: tokenizer.decode(
            ids,
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
        )

    async def _migration_replay_text(self, request: ChatCompletionRequest) -> str:
        """The text of migration_resume.output_ids: what the client already has."""
        resume = request.migration_resume
        return await self.tokenizer_manager.run_in_request_preprocessor(
            lambda: chat_migration.decode_output_text(
                self._migration_decode(request),
                prompt_ids=resume.origin_input_ids,
                output_ids=resume.output_ids,
            )
        )

    def _migration_handoff(
        self,
        request: ChatCompletionRequest,
        index: int,
        finish_reason: dict,
        segment_reasoning_tokens: int,
    ) -> tuple[dict[str, Any], bool]:
        """The hand-off event payload, and whether the output was cut back to
        a whole character (its last text then ends in replacement characters)."""
        origin_input_ids, output_ids = chat_migration.handoff_split(
            finish_reason, request.migration_resume
        )
        kept = chat_migration.complete_char_output_len(
            self._migration_decode(request),
            prompt_ids=origin_input_ids,
            output_ids=output_ids,
        )
        payload = chat_migration.handoff_payload(
            index=index,
            origin_input_ids=origin_input_ids,
            output_ids=output_ids[:kept],
            kv_flushed_tokens=finish_reason.get("kv_flushed_tokens", 0),
            reasoning_tokens=self._migration_reasoning_tokens(
                request, segment_reasoning_tokens
            ),
        )
        return payload, kept < len(output_ids)

    @staticmethod
    def _migration_reasoning_tokens(
        request: ChatCompletionRequest, segment_reasoning_tokens: int
    ) -> int:
        """Reasoning tokens of the whole request at a hand-off: the engine only
        counts this segment, the earlier ones arrive in migration_resume."""
        resume = request.migration_resume
        earlier = resume.reasoning_tokens if resume is not None else 0
        return earlier + (segment_reasoning_tokens or 0)

    def _set_response_parser_context(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        adapted_request: GenerateReqInput,
        *,
        tool_call_constraint: ToolCallConstraint | None,
        tools: List[Tool],
        template_tool_call_grammar: bool = False,
        message_start_tool_call_constraint: (
            Callable[[], ToolCallConstraint | None] | None
        ) = None,
        prompt_ids: Optional[List[int]] = None,
    ) -> None:
        """Give response-template parsers the rendered assistant prefill.

        `tools` are the tools whose calls the tool-call parser reads.
        `prompt_ids` overrides the engine prompt when it holds earlier output."""
        prefix = adapted_request.text
        if prompt_ids is None:
            prompt_ids = adapted_request.input_ids
        if not isinstance(prefix, str) and prompt_ids:
            prefix = self.tokenizer_manager.tokenizer.decode(
                prompt_ids,
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
            )
        prefix = prefix or ""
        request._response_parser_prefix = prefix
        request._response_parser_tool_grammar = template_tool_call_grammar
        sampling_params = adapted_request.sampling_params or {}
        if template_tool_call_grammar:
            self._fit_tool_call_grammar_to_prefix(
                request,
                adapted_request,
                sampling_params,
                prefix,
                message_start_tool_call_constraint,
            )
        # Structural tags, regex and EBNF can describe the template's own
        # framing, so only JSON-schema output bypasses the template.
        if sampling_params.get("json_schema"):
            self._set_json_grammar_start(
                request,
                adapted_request,
                sampling_params,
                prefix,
                tool_call_constraint,
                tools,
            )

    def _fit_tool_call_grammar_to_prefix(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        adapted_request: GenerateReqInput,
        sampling_params: dict[str, Any],
        prefix: str,
        message_start_tool_call_constraint: (
            Callable[[], ToolCallConstraint | None] | None
        ),
    ) -> None:
        """Fit the template's tool-call grammar to where `prefix` leaves the
        output: at the message start, inside an answer, or after reasoning."""
        detector = self._reasoning_detector
        if not isinstance(detector, ResponseTemplateReasoningDetector):
            return
        starts_message = detector.starts_message(prefix)
        message_start_constraint = (
            message_start_tool_call_constraint()
            if starts_message and message_start_tool_call_constraint is not None
            else None
        )
        if message_start_constraint is not None:
            # Output that starts the assistant message may skip the reasoning,
            # so the grammar then covers the reasoning from the first token.
            tag = message_start_constraint[1]
            sampling_params["structural_tag"] = json.dumps(
                tag.model_dump(by_alias=True)
            )
            set_request_reasoning_in_grammar(
                sampling_params, adapted_request.require_reasoning
            )
        elif (
            request.tool_choice in ("auto", "none")
            and (rest := detector.answer_rest_structural_tag(prefix)) is not None
        ):
            # A continued answer never reaches the reasoning end the grammar
            # would wait for, so its grammar covers only the rest of the answer.
            sampling_params["structural_tag"] = json.dumps(rest)
            adapted_request.require_reasoning = False
        elif (
            request.tool_choice == "auto"
            and adapted_request.require_reasoning
            and starts_message
        ):
            # The grammar would wait for the reasoning end, which output that
            # skips the reasoning never reaches.
            raise ValueError(
                "cannot enforce automatic tool choice on output that may skip "
                "the reasoning for this response template"
            )

    def _frame_kimi_k3_json_response(
        self,
        sampling_params: dict[str, Any],
        tool_call_constraint: ToolCallConstraint | None,
        require_reasoning: bool,
        answer_prefilled: bool = False,
        canonical_schema: Optional[dict[str, Any]] = None,
        require_canonical_schema: bool = False,
    ) -> None:
        """Move a JSON response format into the K3 response block it is
        written in, so the grammar admits the block's markers."""
        json_schema = sampling_params.get("json_schema")
        # A JSON tool-call constraint is the forced call itself, not an answer.
        if json_schema is None or (
            tool_call_constraint is not None
            and tool_call_constraint[0] == "json_schema"
        ):
            return
        if answer_prefilled:
            raise ValueError(
                "To enforce a strict json_schema response format with Kimi K3, "
                "remove the assistant answer prefix. To keep the prefix with "
                "prompt-only schema guidance, set response_format.json_schema.strict to false."
            )
        if (
            canonical_schema is None
            and require_canonical_schema
            and self._resolves_kimi_k3_tool_schemas()
        ):
            # Constraining the raw schema would serve what walle rejects.
            raise KimiK3ToolSchemaInternalError(
                "Kimi K3 strict json_schema response format reached the response "
                "grammar without a canonical schema; the entry point must await "
                "_resolve_kimi_k3_tool_schemas first."
            )
        schema = (
            canonical_schema
            if canonical_schema is not None
            else json.loads(json_schema)
        )
        # The structural tag compiles the schema without this check.
        validate_xgrammar_json_schema(schema)
        tag = KimiK3Detector().get_json_response_structural_tag(
            schema,
            thinking_mode=require_reasoning and self.reasoning_parser is None,
            max_whitespace_cnt=get_serving().constrained_json_max_whitespace_cnt,
        )
        sampling_params["structural_tag"] = convert_json_schema_to_str(
            tag.model_dump(by_alias=True)
        )
        del sampling_params["json_schema"]
        # Inside a JSON string the block's markers are plain text, so a model
        # that ends the turn there never leaves the grammar and runs to
        # max_tokens; stopping on the message close ends it at once. The
        # response close is not a stop: trimming it would hide the marker the
        # reasoning parser uses to recognize an answer that skipped thinking.
        self._append_kimi_k3_marker_stop(sampling_params, MESSAGE_CLOSE)

    def _kimi_k3_marker_stop_ids(self, marker: str) -> list[int] | None:
        """The special-token ids the model generates for a K3 marker, or None
        when the tokenizer does not encode it as `<|open|>`/`<|close|>`, name,
        `<|sep|>`."""
        if marker in self._kimi_k3_marker_ids:
            return self._kimi_k3_marker_ids[marker]
        ids = None
        tokenizer = self.tokenizer_manager.tokenizer
        if tokenizer is not None:
            encoded = tokenizer.encode(marker, add_special_tokens=False)
            head = marker[: marker.index("|>") + 2]
            tail = marker[marker.rindex("<|") :]
            if (
                isinstance(encoded, list)
                and 3 <= len(encoded) <= 8
                and all(type(token_id) is int for token_id in encoded)
                and encoded[0] == tokenizer.convert_tokens_to_ids(head)
                and encoded[-1] == tokenizer.convert_tokens_to_ids(tail)
            ):
                ids = encoded
        if ids is None:
            logger.warning(
                "Kimi K3 marker %r is not a special-token sequence; stopping on "
                "its text instead",
                marker,
            )
        self._kimi_k3_marker_ids[marker] = ids
        return ids

    def _kimi_k3_generation_prefix(self, prompt_ids: list[int]) -> list[int]:
        """The opened think or response channel ending ``prompt_ids``, or []
        when the prompt does not end with one of those markers."""
        tail = list(prompt_ids[-self._KIMI_K3_GENERATION_STUB_TOKENS :])
        for marker in (THINK_OPEN, RESPONSE_OPEN):
            if self._kimi_k3_marker_stop_ids(marker) == tail:
                return tail
        return []

    def _append_kimi_k3_marker_stop(
        self, sampling_params: dict[str, Any], marker: str
    ) -> None:
        """Stop where the model generates a K3 marker. As a token sequence it
        excludes the marker, matches only the special tokens and costs no
        per-step decode; the same text spelled with ordinary tokens does not stop."""
        ids = self._kimi_k3_marker_stop_ids(marker)
        if ids is None:
            _append_stop(sampling_params, marker)
        else:
            append_request_stop_token_sequence(sampling_params, ids)

    def _stop_kimi_k3_undeclared_tool_calls(
        self, sampling_params: dict[str, Any], tool_call_parsing_active: bool
    ) -> None:
        """With no tool-call parser to read it, a tools channel is a call to an
        undeclared tool; the official API returns none and ends there. Stopping
        at its open marker also spares generating the call. The parser still
        passes marker text spelled with ordinary tokens through as content."""
        if not tool_call_parsing_active:
            self._append_kimi_k3_marker_stop(sampling_params, TOOLS_OPEN)

    def _keep_kimi_k3_tool_calls_from_client_stops(
        self,
        sampling_params: dict[str, Any],
        *,
        tool_call_parsing_active: bool,
        server_stop: list[str],
    ) -> None:
        if not tool_call_parsing_active:
            return
        token_ids = self._kimi_k3_marker_stop_ids(TOOLS_OPEN)
        if token_ids is None:
            return
        set_request_tool_calls_start(
            sampling_params, token_ids=token_ids, server_stop_strs=server_stop
        )

    def _stop_kimi_k3_reasoning_without_thinking(
        self,
        sampling_params: dict[str, Any],
        chat_template_kwargs: dict[str, Any] | None,
        *,
        continuing_answer: bool = False,
    ) -> None:
        """Stop a stray think close when generation starts in the response channel."""
        if not continuing_answer and (chat_template_kwargs or {}).get("thinking", True):
            return
        # In a JSON answer the marker can only be text in a string, where stopping
        # would cut the JSON; run before the K3 framing replaces the json_schema.
        if sampling_params.get("json_schema"):
            return
        self._append_kimi_k3_marker_stop(sampling_params, THINK_CLOSE)

    def _kimi_k3_think_ban_rule(self) -> tuple[int, tuple[int, int]] | None:
        """``(think, (<|open|>, <|close|>))`` as the model generates them, or None
        when the tokenizer does not encode the two think markers as a special
        token, the same name token and the same ``<|sep|>``."""
        if self._kimi_k3_think_ban_rule_cache is not _UNSET:
            return self._kimi_k3_think_ban_rule_cache
        rule = None
        open_ids = self._kimi_k3_marker_stop_ids(THINK_OPEN)
        close_ids = self._kimi_k3_marker_stop_ids(THINK_CLOSE)
        if (
            open_ids is not None
            and close_ids is not None
            and len(open_ids) == len(close_ids) == 3
            and open_ids[0] != close_ids[0]
            # Both markers spell the channel name and the separator alike.
            and open_ids[1:] == close_ids[1:]
        ):
            rule = (open_ids[1], (open_ids[0], close_ids[0]))
        else:
            logger.warning(
                "Kimi K3 think markers are not three-token special sequences; "
                "the think channel mask is unavailable"
            )
        self._kimi_k3_think_ban_rule_cache = rule
        return rule

    def _ban_kimi_k3_think_channel_without_thinking(
        self,
        sampling_params: dict[str, Any],
        chat_template_kwargs: dict[str, Any] | None,
        *,
        continuing_answer: bool = False,
    ) -> None:
        """With thinking off or a resumed answer, generation starts inside
        the response channel. Masking ``think`` right after ``<|open|>`` and
        ``<|close|>`` prevents a stray think marker from switching channels.

        The mask is conditional, so the same token stays free in ordinary text.
        The think-close stop (_stop_kimi_k3_reasoning_without_thinking) remains
        the fallback wherever the mask does not apply."""
        rule = None
        if envs.SGLANG_K3_THINKING_OFF_BAN_THINK.get() and (
            continuing_answer or not (chat_template_kwargs or {}).get("thinking", True)
        ):
            rule = self._kimi_k3_think_ban_rule()
        # Always set or clear: the key is private, not a client parameter.
        if rule is None:
            clear_request_conditional_token_ban(sampling_params)
        else:
            banned, after = rule
            set_request_conditional_token_ban(
                sampling_params, banned=banned, after=after
            )

    def _set_json_grammar_start(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        adapted_request: GenerateReqInput,
        sampling_params: dict[str, Any],
        prefix: str,
        tool_call_constraint: ToolCallConstraint | None,
        tools: List[Tool],
    ) -> None:
        """Record where JSON-schema output starts, framing a JSON answer with
        the template's own grammar where it can."""
        detector = self._reasoning_detector
        # The scheduler defers the grammar to the reasoning's end only when
        # the reasoning parser's think_end_token encodes to token ids.
        reasoning_gated = (
            adapted_request.require_reasoning
            and detector is not None
            and bool(detector.get_think_end_token_ids(self.tokenizer_manager.tokenizer))
        )
        request._response_parser_grammar_start = (
            GRAMMAR_AFTER_REASONING if reasoning_gated else GRAMMAR_FROM_START
        )
        # Unless the schema is the required/named tool call itself, the JSON
        # is response data, and template syntax inside its strings is literal.
        json_answer = (
            tool_call_constraint is None or tool_call_constraint[0] != "json_schema"
        )
        # A JSON answer released at the reasoning end still opens the answer;
        # the forced tool-call array stays bare JSON.
        if (
            reasoning_gated
            and json_answer
            and isinstance(detector, ResponseTemplateReasoningDetector)
        ):
            tag, from_start = self._json_answer_structural_tag(
                request,
                detector,
                json.loads(sampling_params["json_schema"]),
                prefix,
                tools,
            )
            if tag is not None:
                sampling_params["structural_tag"] = json.dumps(tag)
                del sampling_params["json_schema"]
                set_request_reasoning_in_grammar(sampling_params, from_start)
                request._response_parser_grammar_start = GRAMMAR_AT_ANSWER
        # The template's JSON-answer grammar admits native calls instead of
        # the answer, which tool extraction still reads.
        request._response_parser_json_response_format = (
            json_answer and request._response_parser_grammar_start != GRAMMAR_AT_ANSWER
        )

    def _json_answer_structural_tag(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        detector: ResponseTemplateReasoningDetector,
        json_schema: Any,
        prefix: str,
        tools: List[Tool],
    ) -> tuple[dict[str, Any] | None, bool]:
        """The template's tag for a JSON answer, and whether it covers the
        output from the first token."""
        # Calls instead of the answer take the template's framing, which only
        # a response-template tool parser reads.
        tool_detector = FunctionCallParser.ToolCallParserEnum.get(self.tool_call_parser)
        tool_dicts = []
        if (
            tools
            and tool_detector is not None
            and issubclass(tool_detector, ResponseTemplateToolDetector)
        ):
            parser = FunctionCallParser(
                tools, self.tool_call_parser, tokenizer=self.tokenizer_manager.tokenizer
            )
            tool_dicts = [tool.model_dump() for tool in parser.structural_tag_tools()]
        parallel_tool_calls = request.parallel_tool_calls is not False
        from_start = detector.starts_message(prefix)
        tag = detector.json_answer_structural_tag(
            json_schema,
            tools=tool_dicts,
            parallel_tool_calls=parallel_tool_calls,
            message_start=from_start,
        )
        if tag is None and from_start:
            from_start = False
            tag = detector.json_answer_structural_tag(
                json_schema,
                tools=tool_dicts,
                parallel_tool_calls=parallel_tool_calls,
            )
        return tag, from_start

    def _takes_turn_grammar(
        self, request: ChatCompletionRequest, *, output_constrained: bool
    ) -> bool:
        """Whether a turn nothing else constrains takes the template's grammar."""
        return (
            request.tool_choice in ("auto", "none")
            and not (
                output_constrained
                or request.regex
                or request.ebnf
                or (
                    request.response_format is not None
                    and request.response_format.type != "text"
                )
            )
            and self._template_turn_grammar()
        )

    def _record_template_tool_call_grammar(
        self,
        request: ChatCompletionRequest,
        result: MessageProcessingResult,
        parser: FunctionCallParser,
    ) -> None:
        """Record whether the tool-call constraint is the template's own
        grammar, which parsing then relies on."""
        tool_call_constraint = result.tool_call_constraint
        client_grammar = (
            request.regex
            or request.ebnf
            or (
                request.response_format is not None
                and request.response_format.type == "structural_tag"
            )
        )
        # A client grammar replaces the tag that holds automatic calls to strictness
        # or count; a JSON answer is checked where its tag is derived.
        if (
            request.tool_choice == "auto"
            and tool_call_constraint is not None
            and client_grammar
        ):
            raise ValueError(
                "cannot enforce strict tools or parallel_tool_calls=False with "
                "automatic tool choice under another output constraint for "
                "this response template"
            )
        result.template_tool_call_grammar = (
            tool_call_constraint is not None
            and tool_call_constraint[0] == "structural_tag"
            # Another output constraint replaces the tool-call tag.
            and not (
                client_grammar
                or (
                    request.response_format is not None
                    and request.response_format.type != "text"
                )
            )
        )
        if result.template_tool_call_grammar:
            result.message_start_tool_call_constraint = lambda: (
                self._message_start_tool_call_constraint(request, result, parser)
            )

    def _message_start_tool_call_constraint(
        self,
        request: ChatCompletionRequest,
        result: MessageProcessingResult,
        parser: FunctionCallParser,
    ) -> ToolCallConstraint | None:
        """The template tool-call constraint for output that starts the
        assistant message, which it then covers from the first token."""
        tag = parser.detector.get_structural_tag(
            tools=parser.structural_tag_tools(),
            tool_choice=request.tool_choice,
            thinking_mode=result.require_reasoning,
            parallel_tool_calls=request.parallel_tool_calls,
            message_start=True,
        )
        return None if tag is None else ("structural_tag", tag)

    def _settle_response_template_stop(
        self,
        text: str,
        finish_reason: dict[str, Any] | None,
        request: ChatCompletionRequest | ResponsesRequest,
        output: str,
    ) -> str:
        """Restore a stopped call's closer or trim a stop after an answer."""
        if not isinstance(finish_reason, dict) or not (
            request._response_parser_tool_grammar
            or request._response_parser_grammar_start is not None
        ):
            return text
        matched = finish_reason.get("matched")
        tokenizer = self.tokenizer_manager.tokenizer
        closer = tool_close_tokens(self.tool_call_parser, tokenizer).get(matched)
        if request._response_parser_tool_grammar:
            if (
                finish_reason.get("type") != "stop"
                or not isinstance(matched, int)
                or (
                    # A caller's own stop token may end the call anywhere.
                    isinstance(request, ChatCompletionRequest)
                    and matched in (request.stop_token_ids or ())
                )
            ):
                return text
            detector = FunctionCallParser.ToolCallParserEnum[self.tool_call_parser](
                tokenizer=tokenizer,
                prefix=request._response_parser_prefix,
                tools=request.tools,
                constrained=True,
            )
            if closer is None:
                return text + (detector.open_call_closer(output) or "")
            trim = detector.open_call_closer(output[: -len(closer)]) is None
        else:
            trim = request._response_parser_grammar_start == GRAMMAR_FROM_START
        if (
            not closer
            or not text.endswith(closer)
            or (isinstance(request, ChatCompletionRequest) and request.no_stop_trim)
        ):
            return text
        if not request._response_parser_tool_grammar and not trim:
            # Check the whole output: an earlier streamed chunk may open JSON.
            detector = self._reasoning_detector
            if isinstance(detector, ResponseTemplateReasoningDetector):
                parser = ReasoningParser(
                    model_type=self.reasoning_parser,
                    request=request,
                    tokenizer=tokenizer,
                )
                trim = parser.detector.json_output_started(output)
            else:
                trim = detector.think_end_token in output
        return text[: -len(closer)] if trim else text

    def _template_turn_grammar(self) -> bool:
        tool_detector = FunctionCallParser.ToolCallParserEnum.get(self.tool_call_parser)
        return (
            envs.SGLANG_ENABLE_RESPONSE_TEMPLATE_TURN_GRAMMAR.get()
            and tool_detector is not None
            and issubclass(tool_detector, ResponseTemplateToolDetector)
            and tool_detector.constrains_every_turn
            # Other backends cannot compile its structural tag.
            and self.tokenizer_manager.config_value("grammar_backend") == "xgrammar"
        )

    def _requires_response_template_detokenization(
        self, request: ChatCompletionRequest
    ) -> bool:
        if isinstance(self._reasoning_detector, ResponseTemplateReasoningDetector):
            return True

        tool_detector = FunctionCallParser.ToolCallParserEnum.get(self.tool_call_parser)
        return (
            request.tool_choice != "none"
            and bool(self._effective_tools(request))
            and tool_detector is not None
            and issubclass(tool_detector, ResponseTemplateToolDetector)
        )

    def _process_messages(
        self,
        request: ChatCompletionRequest,
        is_multimodal: bool,
        *,
        output_constrained: bool = False,
        prompt_only: bool = False,
    ) -> MessageProcessingResult:
        if self.is_minimax_m3:
            # Settle the request's own thinking and effort first; server defaults
            # only fill what it left unset.
            _normalize_minimax_m3_request(request)
        if self.default_chat_template_kwargs:
            ctk = dict(request.chat_template_kwargs or {})
            for k, v in self.default_chat_template_kwargs.items():
                ctk.setdefault(k, v)
            request.chat_template_kwargs = ctk
            effort = ctk.get("reasoning_effort")
            if effort is not None and request.reasoning_effort is None:
                request.reasoning_effort = effort

        if self.is_minimax_m3:
            _normalize_minimax_m3_request(request)

        normalize_hunyuan_reasoning_effort(
            request, self.reasoning_parser, self.template_manager.reasoning_config
        )

        # GptOss model needs to keep special tokens for harmony parsing
        if self.is_gpt_oss or self.is_gemma4:
            request.skip_special_tokens = False

        self._patch_reasoning_skip_special_tokens(request)

        effective_tools = self._effective_tools(request)
        tool_calls_allowed = request.tool_choice != "none" and (
            bool(effective_tools) or isinstance(request.tool_choice, AllowedToolChoice)
        )
        tools = None
        if tool_calls_allowed:
            request.skip_special_tokens = False
            if isinstance(request.tool_choice, ToolChoice):
                tools = [
                    item.model_dump()
                    for item in request.tools or []
                    if item.function.name == request.tool_choice.function.name
                ] or None
            elif request.tools:
                tools = [item.model_dump() for item in request.tools]
                if self.tool_call_parser == "muse" and request._template_tools:
                    tools = request._template_tools

        if prompt_only:
            return self._render_message_prompt(
                request, tools=tools, is_multimodal=is_multimodal
            )

        thinking_mode = self._get_reasoning_from_request(request)
        # SGLang's ReasonerGrammarBackend owns the reasoning prefix
        # when --reasoning-parser is configured, so builtin xgrammar
        # tags must describe only the post-reasoning tool-call suffix.
        xgrammar_reasoning = thinking_mode and (self.reasoning_parser is None)
        tool_call_constraint = None
        template_tool_parser = None

        # A grammar reaching its terminal state ends generation regardless of
        # `ignore_eos`, so only install it when the request allows tool calls.
        glm_constraint = (
            FunctionCallParser.ToolCallParserEnum.get(self.tool_call_parser)
            is Glm47MoeDetector
            and bool(effective_tools)
            and request.tool_choice != "none"
            and not any(tool.function.strict for tool in effective_tools)
        )
        if glm_constraint:
            enable_thinking = (request.chat_template_kwargs or {}).get(
                "enable_thinking"
            )
            parser = FunctionCallParser(effective_tools, self.tool_call_parser)
            tool_call_constraint = parser.get_structure_constraint(
                request.tool_choice,
                parallel_tool_calls=request.parallel_tool_calls,
                thinking_mode=(
                    True if enable_thinking is None else bool(enable_thinking)
                ),
            )

        tool_call_stop = None
        required_parsed_natively = glm_constraint
        kimi_k3_tool_grammar = (
            self.chat_encoding_spec == "kimi_k3" and self.tool_call_parser == "kimi_k3"
        )
        if tool_calls_allowed:
            if self.tool_call_parser and not glm_constraint:
                parser = FunctionCallParser(
                    self._kimi_k3_constraint_tools(
                        request=request, tools=effective_tools
                    ),
                    self.tool_call_parser,
                    tokenizer=self.tokenizer_manager.tokenizer,
                )
                tool_call_constraint = parser.get_structure_constraint(
                    request.tool_choice,
                    parallel_tool_calls=request.parallel_tool_calls,
                    thinking_mode=xgrammar_reasoning,
                    # With reasoning off, the K3 encoder's generation prompt
                    # opens the response channel, so a forced call has to close
                    # it before the tools section.
                    response_channel_open=(
                        self.chat_encoding_spec == "kimi_k3" and not thinking_mode
                    ),
                )
                if (
                    tool_call_constraint is not None
                    and tool_call_constraint[0] == "structural_tag"
                    and self._reasoning_detector is not None
                    # Template tags exclude their own field closers,
                    # which can be the think literals (Beam's <|end|>).
                    and not isinstance(parser.detector, ResponseTemplateToolDetector)
                ):
                    # Same ownership rule: the reasoning parser handles think
                    # tokens, so the grammar must not forbid them in free text.
                    strip_structural_tag_excludes(
                        tool_call_constraint[1],
                        (
                            self._reasoning_detector.think_start_token,
                            self._reasoning_detector.think_end_token,
                        ),
                    )
                required_parsed_natively = parser.detector.parses_required_natively()
                if isinstance(parser.detector, ResponseTemplateToolDetector):
                    template_tool_parser = parser
                if self.chat_encoding_spec == "kimi_k3":
                    tool_call_stop = parser.detector.eot_token
            if (
                tool_call_constraint is None
                and not required_parsed_natively
                and not kimi_k3_tool_grammar
                and (
                    request.tool_choice == "required"
                    or isinstance(request.tool_choice, ToolChoice)
                )
            ):
                json_schema = get_json_schema_constraint(
                    effective_tools,
                    request.tool_choice,
                    parallel_tool_calls=request.parallel_tool_calls,
                )
                tool_call_constraint = ("json_schema", json_schema)
        elif effective_tools and kimi_k3_tool_grammar:
            tool_call_constraint = (
                "structural_tag",
                KimiK3Detector().get_structural_tag(
                    effective_tools,
                    tool_choice="none",
                    thinking_mode=xgrammar_reasoning,
                    answer_prefilled=kimi_k3_partial_answer_prefilled(request),
                ),
            )

        if tool_call_constraint is None and self._takes_turn_grammar(
            request, output_constrained=output_constrained
        ):
            # Unconstrained turns still take the template's framing: reasoning,
            # then calls with any arguments or the answer.
            if template_tool_parser is None:
                template_tool_parser = FunctionCallParser(
                    [],
                    self.tool_call_parser,
                    tokenizer=self.tokenizer_manager.tokenizer,
                )
            tag = template_tool_parser.detector.get_structural_tag(
                tools=template_tool_parser.structural_tag_tools(),
                tool_choice=request.tool_choice,
                thinking_mode=xgrammar_reasoning,
                parallel_tool_calls=request.parallel_tool_calls,
            )
            if tag is not None:
                tool_call_constraint = ("structural_tag", tag)

        result = self._render_message_prompt(
            request, tools=tools, is_multimodal=is_multimodal
        )

        if tool_call_stop is not None:
            if isinstance(result.stop, str):
                result.stop = [result.stop]
            elif result.stop is None:
                result.stop = []
            else:
                result.stop = list(result.stop)
            if tool_call_stop not in result.stop:
                result.stop.append(tool_call_stop)
            result.server_stop = result.server_stop + [tool_call_stop]

        # Configured after rendering so the detokenization options never reach
        # the chat template.
        if self._requires_response_template_detokenization(request):
            configure_response_template_request(request)
            result.uses_response_template = True
        result.tool_call_constraint = tool_call_constraint
        result.require_reasoning = thinking_mode
        if template_tool_parser is not None and result.uses_response_template:
            self._record_template_tool_call_grammar(
                request, result, template_tool_parser
            )
        result.skip_special_tokens = request.skip_special_tokens
        if self.reasoning_parser == "k2_horizon" and thinking_mode:
            parser = ReasoningParser(
                model_type=self.reasoning_parser,
                stream_reasoning=False,
                force_reasoning=True,
                request=request,
                tokenizer=self.tokenizer_manager.tokenizer,
            )
            token_ids = self.tokenizer_manager.tokenizer.encode(
                parser.detector.think_end_token,
                add_special_tokens=False,
            )
            if hasattr(token_ids, "tolist"):
                token_ids = token_ids.tolist()
            if (
                not isinstance(token_ids, list)
                or not token_ids
                or any(
                    type(token_id) is not int or token_id < 0 for token_id in token_ids
                )
            ):
                raise ValueError(
                    "The selected K2 reasoning terminator could not be encoded"
                )
            result.reasoning_end_token_ids = list(token_ids)
        return result

    def _render_message_prompt(
        self,
        request: ChatCompletionRequest,
        *,
        tools: list[dict] | None,
        is_multimodal: bool,
    ) -> MessageProcessingResult:
        # When input_ids are provided, skip template tokenization entirely;
        # only stop tokens and tool_call_constraint are needed.
        if request.input_ids is not None:
            if self.chat_encoding_spec == "kimi_k3":
                self._validated_kimi_k3_partial_message(request)
            return MessageProcessingResult(
                prompt="",
                prompt_ids=request.input_ids,
                image_data=None,
                audio_data=None,
                video_data=None,
                modalities=[],
                stop=request.stop or [],
            )
        if self.template_manager.chat_template_name is None:
            return self._apply_jinja_template(
                request=request, tools=tools, is_multimodal=is_multimodal
            )
        return self._apply_conversation_template(
            request=request, is_multimodal=is_multimodal
        )

    def _apply_jinja_template(
        self,
        request: ChatCompletionRequest,
        tools: list[dict] | None,
        is_multimodal: bool,
    ) -> MessageProcessingResult:
        """Apply Jinja chat template"""
        prompt = ""
        prompt_ids = []
        decoded_prompt = None
        openai_compatible_messages = []
        image_data = []
        video_data = []
        audio_data = []
        modalities = []

        template_content_format = self.template_manager.jinja_template_content_format

        # Try custom encoding first (override in subclass for custom renderers)
        thinking_mode = (
            ThinkingMode.THINKING
            if self._thinking_requested(request)
            else ThinkingMode.CHAT
        )
        messages = [msg.model_dump() for msg in request.messages]
        # The Kimi-K3 encoder parses history tool-call arguments itself and keeps
        # the original bytes of nested values; parsing them here would
        # re-serialize them and change the prompt.
        if self._encoding_adapter is not None or self.chat_encoding_spec != "kimi_k3":
            strict_tool_call_arguments = (
                self._encoding_adapter.strict_tool_call_arguments
                if self._encoding_adapter is not None
                else True
            )
            for message in messages:
                normalize_assistant_tool_call_arguments(
                    message, strict=strict_tool_call_arguments
                )
        if self.chat_encoding_spec == "kimi_k3":
            _truncate_kimi_k3_videos(messages)

        prompt_ids = self._encode_messages(
            copy.deepcopy(messages),
            request,
            thinking_mode,
            tools=tools,
            image_data=image_data,
        )

        if prompt_ids is not None:
            if image_data and not is_multimodal:
                raise ValueError("image input is not supported for this model")
            collects_openai_media = (
                self._encoding_adapter.collects_openai_media
                if self._encoding_adapter is not None
                else self.chat_encoding_spec == "kimi_k3"
            )
            if collects_openai_media:
                for msg_dict in messages:
                    if msg_dict.get("content") is None:
                        msg_dict["content"] = ""
                    process_content_for_template_format(
                        msg_dict,
                        "openai",
                        image_data,
                        video_data,
                        audio_data,
                        modalities,
                    )
        elif self.chat_encoding_spec is not None:
            # dsv32 encoding path
            messages = copy.deepcopy(messages)
            for msg in messages:
                if msg.get("content") is None:
                    msg["content"] = ""

            # The dsv32 encoder is text-only, so parts-list content is flattened first.
            for i, msg in enumerate(messages):
                if isinstance(msg.get("content"), list):
                    messages[i] = process_content_for_template_format(
                        msg, "string", [], [], [], []
                    )

            for msg in messages:
                processed_msg = process_content_for_template_format(
                    msg,
                    template_content_format,
                    image_data,
                    video_data,
                    audio_data,
                    modalities,
                    use_dpsk_v32_encoding=self.chat_encoding_spec == "dsv32",
                )
                msg.update(processed_msg)

            # Handle continue_final_message: separate final assistant message
            messages, assistant_prefix = self._handle_last_assistant_message(
                messages, request
            )

            request_tools = request.tools if tools else None

            # An empty system message hosts the request tools.
            if messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": ""})
            if request_tools:
                messages[0]["tools"] = [tool.model_dump() for tool in request_tools]

            real_input = encoding_dsv32.encode_messages(
                messages, thinking_mode=thinking_mode
            )
            prompt_ids = self.tokenizer_manager.tokenizer.encode(real_input)

            # Append assistant prefix if continue_final_message is enabled
            if assistant_prefix:
                prompt_ids = self._append_assistant_prefix_to_prompt_ids(
                    prompt_ids, assistant_prefix
                )
        else:
            # The M3 template renders tool results by position, not by tool_call_id.
            if (
                self.template_manager.jinja_template_may_reorder_tool_results
                or self.is_minimax_m3
            ):
                messages = self._canonicalize_tool_message_order(
                    messages, sort_text_runs=self.is_minimax_m3
                )
            for msg_dict in copy.deepcopy(messages):
                if msg_dict.get("content") is None:
                    msg_dict["content"] = ""

                # Process content based on detected template format
                processed_msg = process_content_for_template_format(
                    msg_dict,
                    template_content_format,
                    image_data,
                    video_data,
                    audio_data,
                    modalities,
                )

                processed_msg["content"] = normalize_tool_content(
                    processed_msg["role"], processed_msg.get("content")
                )

                openai_compatible_messages.append(processed_msg)

            # Handle continue_final_message: separate final assistant message
            add_generation_prompt = request._format_add_generation_prompt
            assistant_prefix = None
            if add_generation_prompt is None or request.continue_final_message:
                openai_compatible_messages, assistant_prefix = (
                    self._handle_last_assistant_message(
                        openai_compatible_messages, request
                    )
                )

            extra_template_kwargs = {}
            if request.reasoning_effort is not None:
                extra_template_kwargs["reasoning_effort"] = request.reasoning_effort
            if request.chat_template_kwargs:
                extra_template_kwargs.update(request.chat_template_kwargs)

            rc = self.template_manager.reasoning_config
            if rc is not None and rc.effort_kwarg is not None:
                if request.reasoning_effort == "low":
                    extra_template_kwargs.setdefault(rc.effort_kwarg, True)
                elif request.reasoning_effort in ("medium", "high", "max"):
                    logger.warning(
                        "Model '%s' supports only 'low' reasoning effort; "
                        "requested '%s' treated as default thinking",
                        self.tokenizer_manager.served_model_name,
                        request.reasoning_effort,
                    )

            # Split apply_chat_template(tokenize=True) into render + encode so we
            # can skip add_special_tokens=False on tokenizers that don't auto-add
            # specials (Kimi-like, OpenAI-chat analogue of #25265). Chat
            # templates already include role/special tokens, so the encode must
            # avoid double BOS on tokenizers that would add it.
            add_special_tokens = request._format_add_special_tokens
            if add_special_tokens and self._prompt_text_round_trip_is_lossy:
                raise ValueError(
                    "add_special_tokens is not supported with this tokenizer's "
                    "chat template"
                )
            encode_kwargs = (
                {"add_special_tokens": add_special_tokens}
                if self._tokenizer_auto_adds_specials or add_special_tokens
                else {}
            )
            try:
                prompt_ids, decoded_prompt = self._render_and_encode_chat_template(
                    openai_compatible_messages,
                    tools=tools,
                    template_kwargs=extra_template_kwargs,
                    encode_kwargs=encode_kwargs,
                    use_cache=is_multimodal,
                    add_generation_prompt=add_generation_prompt is not False,
                )
            except Exception:
                # If the first attempt fails, try with flat function-only format.
                # Some templates (e.g. Mistral) expect tools without the OpenAI wrapper.
                tools = (
                    [t["function"] if "function" in t else t for t in tools]
                    if tools
                    else None
                )
                try:
                    prompt_ids, decoded_prompt = self._render_and_encode_chat_template(
                        openai_compatible_messages,
                        tools=tools,
                        template_kwargs=extra_template_kwargs,
                        encode_kwargs=encode_kwargs,
                        use_cache=is_multimodal,
                        add_generation_prompt=add_generation_prompt is not False,
                    )
                except _CHAT_TEMPLATE_CLIENT_ERRORS as template_error:
                    # Template errors (e.g., from raise_exception in Jinja templates)
                    # and TypeError (e.g., tojson filter on Jinja2 Undefined variables)
                    # should be treated as client errors (400 BadRequest)
                    raise ValueError(str(template_error)) from template_error

            # Append assistant prefix if continue_final_message is enabled
            if assistant_prefix:
                prompt_ids = self._append_assistant_prefix_to_prompt_ids(
                    prompt_ids, assistant_prefix
                )
                # The cached decode corresponds to prompt_ids before the prefix.
                decoded_prompt = None

            if is_multimodal:
                prompt = (
                    decoded_prompt
                    if decoded_prompt is not None
                    else self.tokenizer_manager.tokenizer.decode(prompt_ids)
                )

        stop = request.stop
        image_data = image_data if image_data else None
        audio_data = audio_data if audio_data else None
        video_data = video_data if video_data else None
        modalities = modalities if modalities else []
        return MessageProcessingResult(
            prompt=prompt,
            prompt_ids=prompt_ids,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            modalities=modalities,
            stop=stop,
        )

    def _render_and_encode_chat_template(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict]],
        template_kwargs: Dict[str, Any],
        encode_kwargs: Dict[str, Any],
        use_cache: bool,
        add_generation_prompt: bool = True,
    ) -> tuple[List[int], Optional[str]]:
        cache_key = None
        if use_cache:
            try:
                # Key order is part of the key: templates render dicts in their given order.
                cache_key = orjson.dumps(
                    (
                        getattr(
                            self.tokenizer_manager.tokenizer,
                            "chat_template",
                            None,
                        ),
                        messages,
                        tools,
                        template_kwargs,
                        encode_kwargs,
                        add_generation_prompt,
                    ),
                )
            except TypeError:
                pass

        if cache_key is not None:
            cached = self._chat_template_cache.get(cache_key)
            if cached is not None:
                self._chat_template_cache.move_to_end(cache_key)
                prompt_ids, decoded_prompt = cached
                return list(prompt_ids), decoded_prompt

        if self._prompt_text_round_trip_is_lossy:
            # Re-encoding rendered text would drop the template's control tokens.
            prompt_ids = self.tokenizer_manager.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                tools=tools,
                return_dict=False,
                **template_kwargs,
            )
        else:
            segments = None
            if self.template_manager.python_chat_template is not None:
                segments = render_chat_segments(
                    self.tokenizer_manager.tokenizer,
                    self.template_manager.python_chat_template,
                    messages,
                    tools=tools,
                    add_generation_prompt=add_generation_prompt,
                    template_kwargs=template_kwargs,
                )
            if segments is not None:
                prompt_ids = encode_prompt_segments(
                    self.tokenizer_manager.tokenizer, segments, encode_kwargs
                )
            else:
                rendered_prompt = self.tokenizer_manager.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    tools=tools,
                    return_dict=False,
                    **template_kwargs,
                )
                prompt_ids = parallel_prompt_encode(
                    self.tokenizer_manager.tokenizer, rendered_prompt, encode_kwargs
                )
        decoded_prompt = (
            self.tokenizer_manager.tokenizer.decode(prompt_ids)
            if cache_key is not None
            else None
        )

        if cache_key is not None:
            self._chat_template_cache[cache_key] = (tuple(prompt_ids), decoded_prompt)
            if len(self._chat_template_cache) > _CHAT_TEMPLATE_CACHE_MAX_SIZE:
                self._chat_template_cache.popitem(last=False)

        return prompt_ids, decoded_prompt

    def _apply_conversation_template(
        self,
        request: ChatCompletionRequest,
        is_multimodal: bool,
    ) -> MessageProcessingResult:
        """Apply conversation template"""
        prompt = ""
        prompt_ids = []
        conv = generate_chat_conv(
            request,
            self.template_manager.chat_template_name,
            # Unlimited-OCR v2 prompts place "<PAGE><image>" per page in the text.
            inline_image_placeholders=self._doc_splitter is not None,
        )

        # If we should continue the final assistant message, adjust the conversation.
        if (
            request.continue_final_message
            and request.messages
            and request.messages[-1].role == "assistant"
        ):
            # Remove the auto-added blank assistant turn, if present.
            if conv.messages and conv.messages[-1][1] is None:
                conv.messages.pop()
            # Rebuild the prompt from the conversation.
            prompt = conv.get_prompt()
            # Strip trailing stop tokens or separators that indicate end-of-assistant.
            if isinstance(conv.stop_str, list):
                for stop_token in conv.stop_str:
                    if prompt.endswith(stop_token):
                        prompt = prompt[: -len(stop_token)]
            elif isinstance(conv.stop_str, str) and prompt.endswith(conv.stop_str):
                prompt = prompt[: -len(conv.stop_str)]
            if conv.sep and prompt.endswith(conv.sep):
                prompt = prompt[: -len(conv.sep)]
            if getattr(conv, "sep2", None) and prompt.endswith(conv.sep2):
                prompt = prompt[: -len(conv.sep2)]
        else:
            prompt = conv.get_prompt()
            if self._get_reasoning_from_request(request) and (
                self._reasoning_detector is None
                or not self._reasoning_detector.thinks_internally
            ):
                # Models with thinks_internally=True think without a leading <think> token
                prompt += "<think>"  # Note(Xinyuan): hard code thinking token

        image_data = conv.image_data if conv.image_data else None
        video_data = conv.video_data if conv.video_data else None
        audio_data = conv.audio_data if conv.audio_data else None
        modalities = conv.modalities if conv.modalities else []
        stop = copy.copy(conv.stop_str or [] if not request.ignore_eos else [])

        if request.stop:
            if isinstance(request.stop, str):
                stop.append(request.stop)
            else:
                stop.extend(request.stop)

        if not is_multimodal:
            prompt_ids = self.tokenizer_manager.tokenizer.encode(prompt)

        return MessageProcessingResult(
            prompt=prompt,
            prompt_ids=prompt_ids,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            modalities=modalities,
            stop=stop,
        )

    @staticmethod
    def _physical_cache_headers(meta_info: Dict[str, Any]) -> Dict[str, str]:
        """Expose prefill reuse (excluding decode-local radix reuse in PD) and the
        shared theoretical 2-hour cache result; both are internal headers."""
        finish_reason = meta_info.get("finish_reason")
        reason = (
            finish_reason.get("type")
            if isinstance(finish_reason, dict)
            else finish_reason
        )
        if reason in ("abort", "error"):
            return {}
        headers = {}
        cache_gt = format_gt_header(meta_info.get("cache_gt"))
        if cache_gt is not None:
            headers[GT_HEADER] = cache_gt
        if get_disagg().disaggregation_mode == "decode":
            # Missing is unknown, not zero; never substitute max(P, D).
            cached_tokens = meta_info.get("prefill_cached_tokens")
        else:
            cached_tokens = meta_info.get("cached_tokens", 0) or 0
        if cached_tokens is not None:
            headers["X-Sgl-Cached-Tokens"] = str(cached_tokens)
        return headers

    def _usage_headers(
        self, meta_info: Dict[str, Any], *, generation_stub_tokens: int = 3
    ) -> Dict[str, str]:
        """Return prefill cache hits, cache-write and optional K3 usage headers.

        Streaming uses the first engine event so prompt-side accounting is
        available even if the stream ends before the final usage frame.
        """
        snapshot = self._reported_cache_usage(
            meta_info, generation_stub_tokens=generation_stub_tokens
        )
        headers = snapshot.response_headers() if snapshot is not None else {}
        prefix = envs.SGLANG_USAGE_HEADER_PREFIX.get()
        if self.chat_encoding_spec == "kimi_k3" and prefix:
            prompt = self._reported_prompt_tokens(
                meta_info, generation_stub_tokens=generation_stub_tokens
            )
            cached = (
                snapshot.read_tokens
                if snapshot is not None
                else min(meta_info.get("cached_tokens", 0) or 0, prompt)
            )
            headers.update(
                {
                    f"{prefix}-Prompt-Tokens": str(prompt),
                    f"{prefix}-Cached-Tokens": str(cached),
                }
            )
        # This name is reserved for prefill reuse, including when the
        # configurable prefix would otherwise expose the Redis read count.
        if prefix.lower() == "x-sgl":
            headers.pop(f"{prefix}-Cached-Tokens", None)
        headers.update(self._physical_cache_headers(meta_info))
        return headers

    async def _handle_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> StreamingResponse | ErrorResponse:
        """Handle streaming chat completion request"""
        # The generator fills usage_headers before yielding its first chunk
        # (from the first engine event's meta_info); the first chunk is awaited
        # below, so the headers are ready when StreamingResponse is built.
        usage_headers: Dict[str, str] = {}
        generator = self._generate_chat_stream(
            adapted_request, request, raw_request, usage_headers=usage_headers
        )

        # Kick-start the generator to trigger validation before HTTP 200 is sent.
        # If validation fails (e.g., context length exceeded), we can still return
        # a proper HTTP 400 error response instead of streaming it as SSE payload.
        try:
            first_chunk = await generator.__anext__()
        except ValueError as e:
            return self.create_error_response(str(e))

        async def prepend_first_chunk():
            yield first_chunk
            async for chunk in generator:
                yield chunk

        return StreamingResponse(
            prepend_first_chunk(),
            media_type="text/event-stream",
            headers=usage_headers or None,
            background=self.tokenizer_manager.create_abort_task(adapted_request),
        )

    async def _generate_chat_stream(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
        usage_headers: Optional[Dict[str, str]] = None,
    ) -> AsyncGenerator[str, None]:
        """Generate streaming chat completion response"""
        created = self._stream_created(request)
        generation_stub_tokens = self._k3_stub_tokens(request)

        # Parsers for tool calls and reasoning
        parser_dict = {}
        reasoning_parser_dict = {}

        # State tracking for streaming
        is_firsts = {}
        # Choices whose end frame (finish_reason) has been yielded.
        ended_choices: set[int] = set()
        stream_offsets = {}
        generated_parts = {}
        n_prev_tokens = {}
        has_tool_calls = {}
        finish_reasons = {}
        # Attach per-frame delta token ids and their selected logprobs when
        # include_internal_content is set. Engine stream events already carry
        # output_ids (a delta in incremental mode; otherwise sliced from the
        # tail by completion_tokens count) and, since the request then always
        # returns logprobs, output_token_logprobs.
        internal_content_on = self._internal_content_requested(request)
        # Internal opt-in: internal_content[] entries also carry the generated
        # position of each token id (StreamOptions validates the dependency).
        internal_positions_on = internal_content_on and bool(
            getattr(request.stream_options, "include_internal_token_positions", False)
        )
        internal_prev_completion: Dict[int, int] = {}
        # Non-incremental mode: engine logprob entries already placed, per choice.
        internal_prev_entries: Dict[int, int] = {}
        # K3 tracks generated tokens per choice (token provenance) for
        # internal_content and for attributing choices[].logprobs to frames.
        k3_track = self.chat_encoding_spec == "kimi_k3" and (
            internal_content_on or bool(request.logprobs)
        )
        token_provenances: Dict[int, KimiTokenProvenance | None] = {}
        # include_internal_content: per choice, an event whose ids are ahead of
        # their logprob entries, held and merged into the next event so no
        # internal_content frame goes out before its scores are known.
        held_events: Dict[int, tuple[dict, int]] = {}
        # K3 with logprobs=true: choices[].logprobs entries no frame carried
        # yet, per choice. Each frame with content carries the entries up to
        # its last generated token, the end frame the rest -- never a
        # logprobs-only frame.
        held_logprobs: Optional[Dict[int, KimiStandardLogprobs]] = (
            {} if self._k3_logprobs_on(request) else None
        )

        # Usage tracking
        prompt_tokens = {}
        reasoning_tokens = {}
        completion_tokens = {}
        cached_tokens = {}
        cache_usage = {}
        hidden_states = {}
        routed_experts = {}
        cached_tokens_details = {}
        spec_tokens_details = {}
        image_tokens = {}
        audio_tokens = {}
        video_tokens = {}
        input_ids: list[int] | None = None
        output_ids: dict[int, list[int]] = {}
        # Decode hot migration: the output a resumed request replays, and the
        # hand-off event that ends a stream instead of a finish chunk.
        resume = request.migration_resume
        replay_text = (
            await self._migration_replay_text(request) if resume is not None else ""
        )
        replayed: set[int] = set()
        handoff: dict[str, Any] | None = None

        stream_started = False
        usage_headers_set = False
        error_aborted = False
        try:
            include_usage, continuous_usage_stats = should_include_usage(
                request.stream_options,
                get_serving().stream_response_default_include_usage,
            )
            # K3 allows top-level usage only in the final choices=[] summary.
            if self.chat_encoding_spec == "kimi_k3":
                continuous_usage_stats = False

            return_input_ids = self._should_return_input_ids(request)
            return_output_ids = self._should_return_output_ids(request)

            ids_framed = (
                raw_request is not None
                and raw_request.headers.get("x-sglext-ids-framed") == "1"
            )

            async for content in self.tokenizer_manager.generate_request(
                adapted_request, raw_request
            ):
                index = content.get("index", 0)
                if resume is not None:
                    content = chat_migration.with_resumed_prompt(
                        content, origin_len=len(resume.origin_input_ids)
                    )
                if internal_content_on:
                    content = self._hold_event_until_scored(
                        content, index, held_events
                    )
                    if content is None:
                        continue

                prompt_tokens[index] = self._reported_prompt_tokens(
                    content["meta_info"],
                    generation_stub_tokens=generation_stub_tokens,
                )
                completion_tokens[index] = content["meta_info"].get(
                    "completion_tokens", 0
                )
                reasoning_tokens[index] = content["meta_info"].get(
                    "reasoning_tokens", 0
                )
                cached_tokens[index] = content["meta_info"].get("cached_tokens", 0)
                if content["meta_info"].get("cache_usage") is not None:
                    cache_usage[index] = self._reported_cache_usage(
                        content["meta_info"],
                        generation_stub_tokens=generation_stub_tokens,
                    )
                hidden_states[index] = content["meta_info"].get("hidden_states", None)
                routed_experts[index] = content["meta_info"].get("routed_experts", None)
                cached_tokens_details[index] = content["meta_info"].get(
                    "cached_tokens_details", None
                )
                if request.return_spec_tokens_details:
                    spec_tokens_details[index] = spec_tokens_details_from_meta_info(
                        content["meta_info"]
                    )
                image_tokens[index] = content["meta_info"].get("image_tokens", 0)
                audio_tokens[index] = content["meta_info"].get("audio_tokens", 0)
                video_tokens[index] = content["meta_info"].get("video_tokens", 0)

                finish_reason = content["meta_info"].get("finish_reason", None)
                finish_reason_type = finish_reason["type"] if finish_reason else None
                if finish_reason_type == chat_migration.MIGRATED_FINISH_TYPE:
                    # Not a finish for the client: relay the last text without
                    # flushing the parsers, whose held-back text the next decode
                    # re-creates by replay; the hand-off event follows the loop.
                    handoff, cut = self._migration_handoff(
                        request,
                        index,
                        finish_reason,
                        content["meta_info"].get("reasoning_tokens", 0),
                    )
                    if cut:
                        content = {
                            **content,
                            "text": chat_migration.trim_unfinished_char(
                                content["text"]
                            ),
                        }
                    finish_reason = finish_reason_type = None

                if return_input_ids and input_ids is None:
                    # The prompt is the full, shared prompt (same across choices
                    # and constant across chunks), so capture it once.
                    chunk_input_ids = content.get("prompt_token_ids")
                    if chunk_input_ids is not None:
                        input_ids = list(chunk_input_ids)

                if return_output_ids:
                    chunk_output_ids = content.get("output_ids")
                    if chunk_output_ids is not None:
                        if get_serving().incremental_streaming_output:
                            accumulated = output_ids.setdefault(index, [])
                            if finish_reason_type == "abort":
                                # The abort chunk carries only unsent ids; still keep
                                # no more than brings the total up to completion_tokens.
                                keep = completion_tokens[index] - len(accumulated)
                                chunk_output_ids = chunk_output_ids[: max(keep, 0)]
                            accumulated.extend(chunk_output_ids)
                        else:
                            # Intermediate chunks share the live state.output_ids
                            # list; the final chunk is a stable copy.
                            output_ids[index] = chunk_output_ids

                # Handle logprobs
                choice_logprobs = None
                if request.logprobs:
                    n_prev_token = n_prev_tokens.get(index, 0)
                    total_output_logprobs = content["meta_info"][
                        "output_token_logprobs_length"
                    ]
                    if n_prev_token < total_output_logprobs:
                        choice_logprobs = self._process_streaming_logprobs(
                            content, n_prev_token, total_output_logprobs
                        ).model_dump()
                    n_prev_tokens[index] = total_output_logprobs
                    if held_logprobs is not None:
                        # K3: entries are placed by output position and
                        # released per frame, so they survive any break below.
                        standard = held_logprobs.get(index)
                        if standard is None:
                            standard = held_logprobs[index] = KimiStandardLogprobs(
                                content["meta_info"].get("id", ""), index
                            )
                        if choice_logprobs is not None:
                            standard.add(
                                place_event_values(
                                    choice_logprobs["content"],
                                    (
                                        content["meta_info"].get(
                                            "output_token_logprobs_segments"
                                        )
                                        if get_serving().incremental_streaming_output
                                        else None
                                    ),
                                    n_prev_token,
                                )
                            )
                        choice_logprobs = None

                # Track finish_reason for each index
                if finish_reason_type:
                    # Abort with an explicit error status_code is a system error
                    # (timeout, OOM, validation): emit a streaming error chunk.
                    # A graceful abort (no status_code, e.g. user-initiated via
                    # /abort_request or session lifecycle cleanup) falls through
                    # to the normal chunk path, matching the non-stream behavior
                    # in tokenizer_manager._handle_abort_finish_reason.
                    if finish_reason_type == "abort" and isinstance(
                        finish_reason.get("status_code"), HTTPStatus
                    ):
                        if self.chat_encoding_spec == "kimi_k3":
                            code = finish_reason["status_code"]
                            if not stream_started:
                                # An abort found before any byte is sent is
                                # raised, and /v1/chat/completions (which awaits
                                # the first chunk) answers it as a plain HTTP
                                # error with a JSON body (spec P0.17), never a
                                # stream whose first frame is the end frame: the
                                # role frame would be missing, and a 200 keeps
                                # the router and the gateway from retrying
                                # elsewhere. A server error does not echo its
                                # message, which can name ranks, rids and peer
                                # addresses; it is logged instead, as not every
                                # abort site logs it.
                                detail = finish_reason.get(
                                    "message", "Generation aborted."
                                )
                                if code >= 500:
                                    logger.warning(
                                        "Request %s aborted before its first frame "
                                        "with status %d: %s",
                                        content["meta_info"]["id"],
                                        code.value,
                                        detail,
                                    )
                                    detail = code.phrase
                                raise HTTPException(
                                    status_code=code.value, detail=detail
                                )
                            # A mid-stream failure may only be expressed
                            # through finish_reason -- an error-only SSE frame
                            # is exactly what the spec forbids. Record it and
                            # let the end-frame path below emit it, mapped onto
                            # server_interrupted.
                            finish_reasons[index] = finish_reason
                            break
                        code = finish_reason["status_code"]
                        error = self.create_streaming_error_response(
                            finish_reason.get("message", "Generation aborted."),
                            code.name,
                            code.value,
                        )
                        yield f"data: {error}\n\n"
                        error_aborted = True
                        break
                    finish_reasons[index] = finish_reason

                # Fill the accounting headers as soon as the first
                # engine event's meta_info arrives (before any byte is yielded;
                # _handle_streaming_request awaits the first chunk).
                if usage_headers is not None and not usage_headers_set:
                    usage_headers.update(
                        self._usage_headers(
                            content["meta_info"],
                            generation_stub_tokens=generation_stub_tokens,
                        )
                    )
                    usage_headers_set = True

                # First chunk with role. A resumed stream continues the message
                # the client already has through the router, so it sends none;
                # the client stream has started either way.
                if is_firsts.get(index, True):
                    is_firsts[index] = False
                    if request.migration_resume is None:
                        # K2 templates require preserved thinking, including empty reasoning.
                        yield self._build_sse(
                            chunk_id=self._wire_id(request, content["meta_info"]["id"]),
                            created=created,
                            model=request.model,
                            index=index,
                            role="assistant",
                            content="",
                            reasoning_content=(
                                ""
                                if self.reasoning_parser == "k2_horizon"
                                and request.separate_reasoning
                                else None
                            ),
                        )
                    stream_started = True

                # Settle the stop token here, where the whole generated text is
                # known even when chunks carry only increments.
                if (
                    request._response_parser_grammar_start is not None
                    or request._response_parser_tool_grammar
                ):
                    incremental = get_serving().incremental_streaming_output
                    if incremental:
                        generated_parts.setdefault(index, []).append(content["text"])
                    if finish_reason_type is not None:
                        output = (
                            "".join(generated_parts[index])
                            if incremental
                            else content["text"]
                        )
                        text = self._settle_response_template_stop(
                            content["text"], finish_reason, request, output
                        )
                        content = {**content, "text": text}

                if replay_text and index not in replayed:
                    replayed.add(index)
                    await self._replay_migrated_output(
                        replay_text=replay_text,
                        content=content,
                        index=index,
                        request=request,
                        created=created,
                        stream_offsets=stream_offsets,
                        reasoning_parser_dict=reasoning_parser_dict,
                        parser_dict=parser_dict,
                        has_tool_calls=has_tool_calls,
                        token_provenances=(
                            token_provenances
                            if internal_content_on
                            and self.chat_encoding_spec == "kimi_k3"
                            else None
                        ),
                    )

                # Delta token ids for this event (incremental mode
                # events already carry the delta), and the engine logprob
                # entries this event delivered, by output position.
                internal_token_ids = None
                internal_token_logprobs = None
                internal_token_start = None
                token_provenance = None
                if internal_content_on or k3_track:
                    meta = content["meta_info"]
                    all_ids = content.get("output_ids") or []
                    output_logprobs = meta.get("output_token_logprobs") or []
                    if get_serving().incremental_streaming_output:
                        # The producer states each event's positions
                        # (output_ids_start, output_token_logprobs_segments):
                        # entries can lag their ids and coalesced sub-events
                        # keep their own offsets.
                        first = meta.get(
                            "output_ids_start", internal_prev_completion.get(index, 0)
                        )
                        event_ids = list(all_ids)
                        internal_prev_completion[index] = first + len(event_ids)
                        placed = place_event_values(
                            output_logprobs,
                            meta.get("output_token_logprobs_segments"),
                            first,
                        )
                    else:
                        # Non-incremental events carry a REFERENCE to the
                        # cumulative output_ids, and backlog coalescing
                        # (_coalesce) concatenates that same reference multiple
                        # times — length-based offsets would slice garbage. Use
                        # the completion_tokens count instead: this event added
                        # positions prev..cur-1. Slice them by position, not
                        # from the tail: the live list may already hold later
                        # tokens (it grows while the role frame is yielded),
                        # and a duplicated concatenation starts with the whole
                        # cumulative list, so positions below cur are stable.
                        cur = meta.get("completion_tokens", 0) or 0
                        first = internal_prev_completion.get(index, 0)
                        event_ids = list(all_ids[first:cur]) if cur > first else []
                        internal_prev_completion[index] = max(cur, first)
                        # The logprob list is the same kind of reference; its
                        # first output_token_logprobs_length entries are output
                        # positions 0.., placed once each as they arrive.
                        logprobs_len = min(
                            meta.get("output_token_logprobs_length") or 0,
                            len(output_logprobs),
                        )
                        prev_entries = internal_prev_entries.get(index, 0)
                        placed = [
                            (p, output_logprobs[p])
                            for p in range(prev_entries, logprobs_len)
                        ]
                        internal_prev_entries[index] = max(prev_entries, logprobs_len)
                    if internal_content_on:
                        by_position = dict(placed)
                        internal_token_ids = event_ids
                        if internal_positions_on:
                            internal_token_start = first
                        internal_token_logprobs = align_token_logprobs(
                            event_ids,
                            [by_position.get(first + i) for i in range(len(event_ids))],
                        )
                    if k3_track:
                        standard = (
                            held_logprobs.get(index)
                            if held_logprobs is not None
                            else None
                        )
                        if standard is not None:
                            standard.note_ids(first + len(event_ids))
                        if index not in token_provenances:
                            try:
                                token_provenances[index] = KimiTokenProvenance(
                                    self.tokenizer_manager.tokenizer,
                                    with_positions=internal_positions_on,
                                    pending_prefix=(
                                        request._kimi_k3_generation_prefix_ids
                                        if internal_content_on
                                        else ()
                                    ),
                                )
                            except ValueError as e:
                                if internal_content_on or standard is None:
                                    raise
                                standard.degrade(str(e))
                                token_provenances[index] = None
                        token_provenance = token_provenances[index]
                        if token_provenance is not None:
                            try:
                                token_provenance.append(event_ids)
                                token_provenance.add_entries(placed)
                            except ValueError as e:
                                if internal_content_on or standard is None:
                                    raise
                                standard.degrade(str(e))
                                token_provenances[index] = token_provenance = None
                # Generate streaming content (override in subclass for custom behavior)
                async for chunk in self._generate_stream_content(
                    content=content,
                    index=index,
                    request=request,
                    created=created,
                    stream_offsets=stream_offsets,
                    reasoning_parser_dict=reasoning_parser_dict,
                    parser_dict=parser_dict,
                    has_tool_calls=has_tool_calls,
                    choice_logprobs=choice_logprobs,
                    finish_reason_type=finish_reason_type,
                    continuous_usage_stats=continuous_usage_stats,
                    prompt_tokens=prompt_tokens,
                    reasoning_tokens=reasoning_tokens,
                    completion_tokens=completion_tokens,
                    internal_token_ids=internal_token_ids,
                    internal_token_logprobs=internal_token_logprobs,
                    token_provenance=token_provenance,
                    held_logprobs=held_logprobs,
                    internal_token_start=internal_token_start,
                ):
                    yield chunk

            if handoff is not None:
                yield chat_migration.handoff_sse(
                    chunk_id=self._wire_id(request, content["meta_info"]["id"]),
                    created=created,
                    model=request.model,
                    migration=handoff,
                )
                yield "data: [DONE]\n\n"
                return

            # Send finish_reason chunks for each index that completed
            for idx, finish_reason_data in finish_reasons.items():
                finish_reason_type = finish_reason_data["type"]

                # Change finish_reason to "tool_calls" if we had tool calls and stopped naturally
                final_finish_reason = finish_reason_type
                if (
                    has_tool_calls.get(idx, False)
                    and finish_reason_type == "stop"
                    and not _incomplete_tool_call_indices(parser_dict.get(idx))
                ):
                    final_finish_reason = "tool_calls"

                matched_stop = finish_reason_data.get("matched")
                # The end frame carries per-choice
                # usage, independent of stream_options.include_usage.
                choice_usage = None
                if self.chat_encoding_spec == "kimi_k3":
                    choice_usage = self._k3_usage(
                        prompt_tokens=prompt_tokens.get(idx, 0),
                        completion_tokens=completion_tokens.get(idx, 0),
                        reasoning_tokens=reasoning_tokens.get(idx, 0) or 0,
                        cached_tokens=cached_tokens.get(idx, 0) or 0,
                        cache_usage=cache_usage.get(idx),
                    )
                yield self._build_sse(
                    chunk_id=self._wire_id(request, content["meta_info"]["id"]),
                    created=created,
                    model=request.model,
                    index=idx,
                    finish_reason=self._wire_finish_reason(final_finish_reason),
                    logprobs=self._end_frame_logprobs(held_logprobs, idx),
                    matched_stop=matched_stop,
                    choice_usage=choice_usage,
                )
                ended_choices.add(idx)

            # Send hidden states if requested
            if request.return_hidden_states and hidden_states:
                for index, choice_hidden_states in hidden_states.items():
                    if choice_hidden_states:
                        response_hidden_states = process_hidden_states_for_response(
                            choice_hidden_states, request.return_hidden_states
                        )
                        hidden_states_chunk = ChatCompletionStreamResponse(
                            id=self._wire_id(request, content["meta_info"]["id"]),
                            created=created,
                            choices=[
                                ChatCompletionResponseStreamChoice(
                                    omit_null_logprobs=self.chat_encoding_spec == "kimi_k3",
                                    index=index,
                                    delta=DeltaMessage(
                                        hidden_states=response_hidden_states
                                    ),
                                    finish_reason=None,  # Hidden states don't need finish_reason
                                )
                            ],
                            model=request.model,
                        )
                        yield f"data: {hidden_states_chunk.model_dump_json()}\n\n"

            sglext_routed = None
            if request.return_routed_experts and routed_experts:
                sglext_routed = next(
                    (v for v in routed_experts.values() if v is not None), None
                )

            sglext_cached_tokens_details = None
            if request.return_cached_tokens_details and cached_tokens_details:
                first_details = next(
                    (v for v in cached_tokens_details.values() if v is not None), None
                )
                if first_details is not None:
                    sglext_cached_tokens_details = cached_tokens_details_from_dict(
                        first_details
                    )

            sglext_spec_tokens_details = None
            if request.return_spec_tokens_details and spec_tokens_details:
                spec_details = [
                    spec_tokens_details[index]
                    for index in sorted(spec_tokens_details)
                    if spec_tokens_details[index] is not None
                ]
                if spec_details:
                    sglext_spec_tokens_details = (
                        spec_details if request.n > 1 else spec_details[0]
                    )

            # Omit token ids after an error abort.
            sglext_input_ids = None
            if return_input_ids and input_ids and not error_aborted:
                sglext_input_ids = list(input_ids)

            sglext_output_ids = None
            if return_output_ids and output_ids and not error_aborted:
                sglext_output_ids = [
                    list(output_ids.get(i, [])) for i in range(request.n)
                ]

            sglext_full = SglExt(
                routed_experts=sglext_routed,
                cached_tokens_details=sglext_cached_tokens_details,
                spec_tokens_details=sglext_spec_tokens_details,
                input_ids=sglext_input_ids,
                output_ids=sglext_output_ids,
            )
            sglext_non_ids, sglext_ids = sglext_full.split_ids()

            if ids_framed:
                # A named SSE event lets transit hops pick the ids out without parsing JSON;
                # the other sglext fields keep the plain data-chunk shape.
                if sglext_non_ids is not None:
                    sglext_chunk = ChatCompletionStreamResponse(
                        id=self._wire_id(request, content["meta_info"]["id"]),
                        created=created,
                        choices=[],
                        model=request.model,
                        sglext=sglext_non_ids,
                    )
                    yield f"data: {sglext_chunk.model_dump_json()}\n\n"
                if sglext_ids is not None:
                    sglext_ids_chunk = ChatCompletionStreamResponse(
                        id=self._wire_id(request, content["meta_info"]["id"]),
                        created=created,
                        choices=[],
                        model=request.model,
                        sglext=sglext_ids,
                    )
                    yield f"event: sglext_ids\ndata: {sglext_ids_chunk.model_dump_json()}\n\n"
            elif sglext_non_ids is not None or sglext_ids is not None:
                sglext_chunk = ChatCompletionStreamResponse(
                    id=self._wire_id(request, content["meta_info"]["id"]),
                    created=created,
                    choices=[],  # sglext is at response level
                    model=request.model,
                    sglext=sglext_full,
                )
                yield f"data: {sglext_chunk.model_dump_json()}\n\n"

            # Additional usage chunk
            if include_usage:
                # Multimodal tokens are per-prompt (input side), so aggregate
                # once per prompt (first choice), matching prompt/cached semantics.
                total_image_tokens = sum(
                    tok for idx, tok in image_tokens.items() if idx % request.n == 0
                )
                total_audio_tokens = sum(
                    tok for idx, tok in audio_tokens.items() if idx % request.n == 0
                )
                total_video_tokens = sum(
                    tok for idx, tok in video_tokens.items() if idx % request.n == 0
                )
                prompt_usage = (prompt_tokens, cached_tokens, cache_usage)
                started = {
                    index: self._k3_generation_started(
                        tokens, finish_reasons.get(index)
                    )
                    for index, tokens in completion_tokens.items()
                }
                if self.chat_encoding_spec == "kimi_k3":
                    choice_of = self._k3_prompt_choices(started, request.n)
                    prompt_usage = tuple(
                        {
                            **values,
                            **{
                                first: values[choice]
                                for first, choice in choice_of.items()
                                if choice in values
                            },
                        }
                        for values in prompt_usage
                    )
                usage = UsageProcessor.calculate_streaming_usage(
                    prompt_usage[0],
                    reasoning_tokens,
                    completion_tokens,
                    cached_tokens=prompt_usage[1],
                    n_choices=request.n,
                    enable_cache_report=get_serving().enable_cache_report,
                    image_tokens=total_image_tokens,
                    audio_tokens=total_audio_tokens,
                    video_tokens=total_video_tokens,
                    cache_usage=prompt_usage[2],
                )
                usage = self._apply_k3_usage_details(
                    usage,
                    reasoning_tokens=sum(reasoning_tokens.values()),
                    cached_tokens=sum(
                        tok
                        for idx, tok in prompt_usage[1].items()
                        if idx % request.n == 0
                    ),
                )
                usage_chunk = ChatCompletionStreamResponse(
                    id=self._wire_id(request, content["meta_info"]["id"]),
                    created=created,
                    choices=[],  # Empty choices array as per OpenAI spec
                    model=request.model,
                    usage=usage,
                )
                yield f"data: {usage_chunk.model_dump_json()}\n\n"

        except Exception as e:
            is_k3 = self.chat_encoding_spec == "kimi_k3"
            if not stream_started or not (is_k3 or isinstance(e, ValueError)):
                raise
            if is_k3:
                # No error-only frame; surface it as a finish_reason on every
                # choice that started and has no end frame yet, each with its
                # remaining logprobs entries.
                logger.warning(
                    "Stream failed mid-response, closing it: %s",
                    e,
                    exc_info=not isinstance(e, ValueError),
                )
                open_choices = sorted(
                    idx
                    for idx, first in is_firsts.items()
                    if not first and idx not in ended_choices
                )
                for idx in open_choices:
                    yield self._build_sse(
                        chunk_id=self._wire_id(request, ""),
                        created=self._stream_created(request),
                        model=request.model,
                        index=idx,
                        finish_reason="server_interrupted",
                        logprobs=self._end_frame_logprobs(held_logprobs, idx),
                        choice_usage=self._k3_usage(
                            prompt_tokens=prompt_tokens.get(idx, 0),
                            completion_tokens=completion_tokens.get(idx, 0),
                            reasoning_tokens=reasoning_tokens.get(idx, 0) or 0,
                            cached_tokens=cached_tokens.get(idx, 0) or 0,
                            cache_usage=cache_usage.get(idx),
                        ),
                    )
            else:
                error = self.create_streaming_error_response(str(e))
                yield f"data: {error}\n\n"

        yield "data: [DONE]\n\n"

    async def _replay_migrated_output(
        self,
        *,
        replay_text: str,
        content: dict[str, Any],
        index: int,
        request: ChatCompletionRequest,
        created: int,
        stream_offsets: dict[int, int],
        reasoning_parser_dict: dict,
        parser_dict: dict,
        has_tool_calls: dict[int, bool],
        token_provenances: Optional[Dict[int, KimiTokenProvenance]],
    ) -> None:
        """Run the output a resumed request's client already has through this
        choice's reasoning and tool-call parsers, discarding what they emit, so
        the stream continues with only new deltas."""
        token_provenance = None
        if token_provenances is not None:
            token_provenance = token_provenances.setdefault(
                index, KimiTokenProvenance(self.tokenizer_manager.tokenizer)
            )
            token_provenance.append(list(request.migration_resume.output_ids))
        replay = {**content, "text": replay_text}
        async for _ in self._generate_stream_content(
            content=replay,
            index=index,
            request=request,
            created=created,
            stream_offsets=stream_offsets,
            reasoning_parser_dict=reasoning_parser_dict,
            parser_dict=parser_dict,
            has_tool_calls=has_tool_calls,
            choice_logprobs=None,
            finish_reason_type=None,
            continuous_usage_stats=False,
            prompt_tokens={},
            reasoning_tokens={},
            completion_tokens={},
            token_provenance=token_provenance,
        ):
            pass
        # The engine's text starts after the replayed output.
        stream_offsets.pop(index, None)

    async def _handle_non_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> ChatCompletionResponse | ErrorResponse | ORJSONResponse:
        """Handle non-streaming chat completion request"""
        try:
            ret = await self.tokenizer_manager.generate_request(
                adapted_request, raw_request
            ).__anext__()
        except ValueError as e:
            return self.create_error_response(str(e))

        if not isinstance(ret, list):
            ret = [ret]

        resume = request.migration_resume
        if resume is not None:
            # Parse the whole message: the earlier output, then this segment's.
            replay_text = await self._migration_replay_text(request)
            ret = [
                {
                    **chat_migration.with_resumed_prompt(
                        item, origin_len=len(resume.origin_input_ids)
                    ),
                    "text": replay_text + item["text"],
                }
                for item in ret
            ]
        finish_reason = ret[0]["meta_info"].get("finish_reason")
        if (
            finish_reason is not None
            and finish_reason["type"] == chat_migration.MIGRATED_FINISH_TYPE
        ):
            # The router resumes it and returns the last segment's full message.
            handoff, _ = self._migration_handoff(
                request,
                0,
                finish_reason,
                ret[0]["meta_info"].get("reasoning_tokens", 0),
            )
            return ORJSONResponse(
                content=chat_migration.handoff_body(
                    object_type="chat.completion",
                    response_id=self._wire_id(request, ret[0]["meta_info"]["id"]),
                    created=int(time.time()),
                    model=request.model,
                    migration=handoff,
                )
            )

        response = self._build_chat_response(
            request,
            ret,
            int(time.time()),
        )

        # Keep the model for internal callers; the HTTP endpoint attaches headers.
        if isinstance(response, ChatCompletionResponse):
            response._response_headers = self._usage_headers(
                ret[0]["meta_info"],
                generation_stub_tokens=self._k3_stub_tokens(request),
            )

        return response

    def _build_chat_response(
        self,
        request: ChatCompletionRequest,
        ret: list[dict[str, Any]],
        created: int,
    ) -> ChatCompletionResponse | ORJSONResponse:
        """Build chat completion response from generation results"""
        if self.chat_encoding_spec == "kimi_k3":
            generation_stub_tokens = self._k3_stub_tokens(request)
            ret = [
                {
                    **item,
                    "meta_info": {
                        **item["meta_info"],
                        "prompt_tokens": self._reported_prompt_tokens(
                            item["meta_info"],
                            generation_stub_tokens=generation_stub_tokens,
                        ),
                        "cache_usage": self._reported_cache_usage(
                            item["meta_info"],
                            generation_stub_tokens=generation_stub_tokens,
                        ),
                    },
                }
                for item in ret
            ]

        choices = []

        # Build sglext at response level (from first ret_item, as these are per-request)
        first_ret = ret[0]
        routed_experts = (
            None
            if request.return_meta_info
            else process_routed_experts_from_ret(first_ret, request)
        )
        cached_tokens_details = process_cached_tokens_details_from_ret(
            first_ret, request
        )
        spec_details = [
            detail
            for detail in (
                process_spec_tokens_details_from_ret(item, request) for item in ret
            )
            if detail is not None
        ]
        spec_tokens_details = (
            spec_details
            if request.n > 1
            else (spec_details[0] if spec_details else None)
        )
        input_ids = None
        if self._should_return_input_ids(request) and "prompt_token_ids" in ret[0]:
            input_ids = list(ret[0]["prompt_token_ids"])
        output_ids = None
        if self._should_return_output_ids(request):
            output_ids = [list(ret_item["output_ids"]) for ret_item in ret]
        response_sglext = None
        if (
            routed_experts
            or cached_tokens_details
            or spec_tokens_details
            or input_ids is not None
            or output_ids is not None
        ):
            response_sglext = SglExt(
                routed_experts=routed_experts,
                cached_tokens_details=cached_tokens_details,
                spec_tokens_details=spec_tokens_details,
                input_ids=input_ids,
                output_ids=output_ids,
            )

        encoding_output = self._encoding_output()
        for idx, ret_item in enumerate(ret):
            # Process logprobs
            choice_logprobs = None
            if request.logprobs:
                choice_logprobs = self._process_response_logprobs(ret_item)

            # Handle hidden states
            hidden_states = process_hidden_states_from_ret(ret_item, request)

            finish_reason = ret_item["meta_info"]["finish_reason"]

            text = self._decode_response(ret_item)
            if isinstance(text, ErrorResponse):
                return ORJSONResponse(content=text.model_dump(), status_code=text.code)
            text = self._settle_response_template_stop(
                text, finish_reason, request, text
            )

            # Handle reasoning content
            reasoning_text = None
            tool_calls = None
            answer_started = False
            if encoding_output is not None:
                reasoning_text, text, tool_calls, finish_reason = (
                    encoding_output.parse_chat_response(
                        request=request,
                        output_ids=ret_item["output_ids"],
                        finish_reason=finish_reason,
                    )
                )
            elif self.reasoning_parser and request.separate_reasoning:
                force_reasoning = (
                    self.template_manager.force_reasoning
                    or self._get_reasoning_from_request(request)
                )
                try:
                    parser = ReasoningParser(
                        model_type=self.reasoning_parser,
                        stream_reasoning=False,
                        force_reasoning=force_reasoning,
                        request=request,
                        tokenizer=self.tokenizer_manager.tokenizer,
                        tool_call_parser_active=self._tool_call_parsing_active(request),
                    )
                    reasoning_text, text = parser.parse_non_stream(text)
                    answer_started = self._answer_started(parser)
                except Exception as e:
                    logger.error(f"Reasoning parsing error: {e}")
                    return self.create_error_response(
                        "Failed to parse reasoning content",
                        err_type="InternalServerError",
                        status_code=500,
                    )

            # Handle tool calls
            effective_tools = self._effective_tools(request)
            if (
                encoding_output is None
                and self._tool_call_parsing_active(request)
                and not answer_started
            ):
                history_tool_calls_cnt = self._get_history_tool_calls_cnt(request)
                tool_calls, text, finish_reason = self._process_tool_calls(
                    text,
                    effective_tools,
                    finish_reason,
                    request.tool_choice,
                    history_tool_calls_cnt,
                    request._response_parser_prefix,
                    grammar_holds_calls(
                        request._response_parser_tool_grammar,
                        request._response_parser_grammar_start,
                    ),
                )

            # Extract prompt_token_ids if requested
            choice_prompt_token_ids = (
                ret_item.get("prompt_token_ids")
                if request.return_prompt_token_ids or request.return_token_ids
                else None
            )
            choice_token_ids = (
                ret_item["output_ids"] if request.return_token_ids else None
            )

            # cache_gt reflects every user's prompts; it stays in internal headers.
            choice_meta_info = (
                {
                    key: value
                    for key, value in ret_item["meta_info"].items()
                    if key not in ("cache_usage", "cache_gt")
                }
                if request.return_meta_info
                else None
            )
            # NOTE: content should not be None but empty string to make sure retokenize consistency.
            reasoning_text, tool_calls = self._get_parsed_response_fields(
                reasoning_text, tool_calls
            )

            choice_data = ChatCompletionResponseChoice(
                index=idx,
                message=ChatMessage(
                    role="assistant",
                    content=text if text else "",
                    tool_calls=tool_calls,
                    # Only K2 templates replay empty reasoning; other parsers report None.
                    reasoning_content=(
                        reasoning_text
                        if reasoning_text or self.reasoning_parser == "k2_horizon"
                        else None
                    ),
                ),
                logprobs=choice_logprobs,
                finish_reason=finish_reason["type"] if finish_reason else None,
                matched_stop=(
                    finish_reason["matched"]
                    if finish_reason and "matched" in finish_reason
                    else None
                ),
                hidden_states=hidden_states,
                prompt_token_ids=choice_prompt_token_ids,
                response_token_ids=choice_token_ids,
                meta_info=choice_meta_info,
            )
            choices.append(choice_data)

        # Calculate usage. Multimodal tokens are per-prompt (input side), so
        # aggregate once per prompt (stride by n), matching prompt/cached semantics.
        image_tokens = sum(
            ret[i]["meta_info"].get("image_tokens", 0)
            for i in range(0, len(ret), request.n)
        )
        audio_tokens = sum(
            ret[i]["meta_info"].get("audio_tokens", 0)
            for i in range(0, len(ret), request.n)
        )
        video_tokens = sum(
            ret[i]["meta_info"].get("video_tokens", 0)
            for i in range(0, len(ret), request.n)
        )
        started = {
            index: self._k3_generation_started(
                r["meta_info"].get("completion_tokens", 0),
                r["meta_info"].get("finish_reason"),
            )
            for index, r in enumerate(ret)
        }
        usage_ret = ret
        if self.chat_encoding_spec == "kimi_k3":
            usage_ret = list(ret)
            for first, choice in self._k3_prompt_choices(started, request.n).items():
                usage_ret[first] = {
                    **ret[first],
                    "meta_info": {
                        **ret[first]["meta_info"],
                        **{
                            key: ret[choice]["meta_info"][key]
                            for key in ("prompt_tokens", "cached_tokens", "cache_usage")
                            if key in ret[choice]["meta_info"]
                        },
                    },
                }
        usage = UsageProcessor.calculate_response_usage(
            usage_ret,
            n_choices=request.n,
            enable_cache_report=get_serving().enable_cache_report,
            image_tokens=image_tokens,
            audio_tokens=audio_tokens,
            video_tokens=video_tokens,
        )
        # The K3 usage rules cover every usage object, non-streaming responses included.
        usage = self._apply_k3_usage_details(
            usage,
            reasoning_tokens=sum(
                r["meta_info"].get("reasoning_tokens", 0) or 0 for r in ret
            ),
            cached_tokens=sum(
                usage_ret[i]["meta_info"].get("cached_tokens", 0) or 0
                for i in range(0, len(usage_ret), request.n)
            ),
        )

        return ChatCompletionResponse(
            id=self._wire_id(request, ret[0]["meta_info"]["id"]),
            created=created,
            model=request.model,
            choices=choices,
            usage=usage,
            metadata=build_endpoint_weight_version_metadata(ret[0]["meta_info"]),
            sglext=response_sglext,
        )

    def _process_response_logprobs(self, ret_item: dict[str, Any]) -> ChoiceLogprobs:
        """Process logprobs for non-streaming response"""
        output_token_logprobs = ret_item["meta_info"]["output_token_logprobs"]
        output_top_logprobs = ret_item["meta_info"].get("output_top_logprobs", None)
        token_logprobs = self._build_token_logprobs_from_raw(
            output_token_logprobs, output_top_logprobs
        )
        return ChoiceLogprobs(content=token_logprobs)

    def _build_token_logprobs_from_raw(
        self,
        output_token_logprobs: list[Any],
        output_top_logprobs: list[Any] | None,
    ) -> list[ChatCompletionTokenLogprob]:
        """Build OpenAI ChatCompletionTokenLogprob from the engine's raw
        ``(logprob, token_id, token_text)`` triples.

        The engine always keeps the real token id in the triple; the token text
        is a *detokenized display* string that loses fragmentary byte-level
        tokens (e.g. the four single-byte BPE pieces of U+20BB7 decode to
        U+FFFD).  Recovering the OpenAI ``bytes`` field from the display text
        therefore corrupts fragments; we recover the true bytes from the token
        id through the GPT-2 byte decoder instead.

        Only byte-level BPE tokenizers (GPT-2 family) use the byte decoder;
        SentencePiece tokenizers (Mistral, Gemma) fall back to the display
        text, so multi-byte characters like é are NOT corrupted to [233].
        """
        tokenizer = self.tokenizer_manager.tokenizer
        from sglang.srt.entrypoints.openai.utils import _is_byte_level_tokenizer

        is_byte_level = _is_byte_level_tokenizer(tokenizer)
        token_logprobs: list[ChatCompletionTokenLogprob] = []

        for token_idx, item in enumerate(output_token_logprobs):
            # item = (logprob, token_id, token_text)
            logprob, token_id, token_text = item
            if is_byte_level:
                token_bytes = token_id_to_bytes(tokenizer, token_id)
            else:
                token_bytes = None
            if token_bytes is None:
                token_bytes = list((token_text or "").encode("utf-8"))

            top_logprobs: list[TopLogprob] = []
            if output_top_logprobs:
                # Both callers pass rows aligned with output_token_logprobs.
                if token_idx < len(output_top_logprobs):
                    top_row = output_top_logprobs[token_idx]
                    if top_row is not None:
                        for top_logprob, top_id, top_text in top_row:
                            if is_byte_level:
                                top_bytes = token_id_to_bytes(tokenizer, top_id)
                            else:
                                top_bytes = None
                            if top_bytes is None:
                                top_bytes = list((top_text or "").encode("utf-8"))
                            top_logprobs.append(
                                TopLogprob(
                                    token=top_text or "",
                                    bytes=top_bytes,
                                    logprob=top_logprob,
                                )
                            )

            token_logprobs.append(
                ChatCompletionTokenLogprob(
                    token=token_text or "",
                    bytes=token_bytes,
                    logprob=logprob,
                    top_logprobs=top_logprobs,
                )
            )

        return token_logprobs

    def _stream_created(self, request: ChatCompletionRequest) -> int:
        """Per-request streaming created timestamp (the K3 streaming format
        requires id/object/created/model constant across frames; computing
        int(time.time()) per frame drifts on long streams). Stored on the
        request object and reused for every frame."""
        created = getattr(request, "_stream_created_ts", None)
        if created is None:
            created = int(time.time())
            request._stream_created_ts = created
        return created

    def _wire_id(self, request: ChatCompletionRequest, meta_id: str) -> str:
        """Wire-level response id: chatcmpl-<24hex> under kimi_k3.

        Pinned per request, not derived per frame. With n>1 the engine assigns
        a separate rid to every sampled choice, so a per-frame derivation emits
        a different id per candidate and breaks the constant-id contract. The
        first event to reach here fixes the value for the whole response. Other encodings keep the raw rid so ops logs still
        correlate.

        Shaped like an ObjectId so ids sort lexicographically by creation time:
        4 bytes of Unix seconds, then 8 bytes hashed from the rid. The rid is
        hashed rather than filtered down to its hex characters -- filtering
        maps distinct rids ("req-a", "req-b") onto one padded id.
        """
        if self.chat_encoding_spec != "kimi_k3":
            return meta_id
        pinned = getattr(request, "_stream_wire_id", None)
        if pinned is not None:
            return pinned
        digest = hashlib.sha256(meta_id.encode("utf-8")).hexdigest()
        wire_id = (
            f"chatcmpl-{self._stream_created(request) & 0xFFFFFFFF:08x}{digest[:16]}"
        )
        request._stream_wire_id = wire_id
        return wire_id

    # "abort" is sglang's internal graceful-abort reason, not a
    # value the K3 wire contract defines. server_interrupted is its documented
    # K3 equivalent, so a client can tell retryable from terminal.
    _K3_WIRE_FINISH_REASONS = {"abort": "server_interrupted"}

    def _wire_finish_reason(self, finish_reason: Optional[str]) -> Optional[str]:
        """Map an sglang finish reason onto the K3 wire vocabulary."""
        if self.chat_encoding_spec != "kimi_k3" or finish_reason is None:
            return finish_reason
        return self._K3_WIRE_FINISH_REASONS.get(finish_reason, finish_reason)

    def _k3_usage(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
        cached_tokens: int,
        cache_usage: CacheUsage | dict[str, int] | None = None,
    ) -> Dict[str, Any]:
        """A complete K3 usage object.

        Both token-detail objects are mandatory on every K3 usage object, as
        integers, 0 when there is nothing to report, so a client can read them
        unconditionally instead of branching on presence.

        cached_tokens deliberately ignores --enable-cache-report: the engine
        always puts the count in meta_info and the flag only gates whether the
        stock response surfaces it, while the usage accounting headers report
        it unconditionally. Gating one and not the other made the header and
        the summary frame disagree whenever a prefix-cache hit landed.
        """
        return self._apply_k3_usage_details(
            UsageProcessor.calculate_token_usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                reasoning_tokens=reasoning_tokens,
                cache_usage=cache_usage,
            ),
            reasoning_tokens=reasoning_tokens,
            cached_tokens=cached_tokens,
        ).model_dump()

    def _apply_k3_usage_details(
        self,
        usage: UsageInfo,
        *,
        reasoning_tokens: int,
        cached_tokens: int,
    ) -> UsageInfo:
        """Fill mandatory K3 token details.

        A no-op under every other encoding, so their usage keeps its shape.
        """
        if self.chat_encoding_spec != "kimi_k3":
            return usage
        # Keep engine completion counters unchanged for decoding and token IDs.
        usage.completion_tokens_details = CompletionTokensDetails(
            reasoning_tokens=int(reasoning_tokens or 0)
        )
        if usage.cache_usage is not None:
            # UsageProcessor has already populated the Redis read/write snapshot.
            return usage
        cached_tokens = min(int(cached_tokens or 0), usage.prompt_tokens)
        if usage.prompt_tokens_details is None:
            usage.prompt_tokens_details = PromptTokensDetails(
                cached_tokens=cached_tokens
            )
        else:
            usage.prompt_tokens_details.cached_tokens = cached_tokens
        return usage

    def create_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
        param: Optional[str] = None,
    ) -> ORJSONResponse:
        """K3 clients expect OpenAI's {"error": {...}} envelope.

        sglang's stock body puts message/type/param/code at the top level, so
        a strict client sees no "error" key at all. Only the K3 surface is
        re-shaped; every other endpoint keeps the historical body.
        """
        if self.chat_encoding_spec != "kimi_k3":
            return super().create_error_response(message, err_type, status_code, param)
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=param,
            code=status_code,
        )
        return ORJSONResponse(
            content={"error": error.model_dump()}, status_code=status_code
        )

    def _process_tool_call_id(
        self,
        call_item: ToolCallItem,
        history_tool_calls_cnt: int,
    ) -> str:
        """Process for generating a new and unique `tool_call_id`"""
        if self.tool_call_parser != "kimi_k2":
            # A simple uuid is sufficient for all models except Kimi-K2, whose
            # chat template requires `functions.{name}:{idx}`.
            tool_call_id = f"call_{uuid.uuid4().hex[:24]}"
            return tool_call_id
        tool_call_id = (
            f"functions.{call_item.name}:"
            f"{history_tool_calls_cnt + call_item.tool_index}"
        )
        logger.debug(
            f"Process tool call idx, parser: {self.tool_call_parser}, tool_call_id: {tool_call_id}, history_cnt: {history_tool_calls_cnt}"
        )
        return tool_call_id

    def _process_tool_calls(
        self,
        text: str,
        tools: list[Any],
        finish_reason: dict[str, Any],
        tool_choice: str | ToolChoice | AllowedToolChoice | None = None,
        history_tool_calls_cnt: int = 0,
        response_parser_prefix: str = "",
        constrained: bool = False,
    ) -> ToolCallProcessingResult:
        """Process tool calls in the response"""

        is_required = tool_choice == "required" or isinstance(tool_choice, ToolChoice)

        # Try model-specific parser when output is in native format.
        # For required/named: only use parser when structural_tag was used
        # as constraint (mirrors the streaming path). For auto: always try.
        if self.tool_call_parser:
            parser = FunctionCallParser(
                tools,
                self.tool_call_parser,
                tokenizer=self.tokenizer_manager.tokenizer,
                tool_choice=tool_choice,
                prefix=response_parser_prefix,
                constrained=constrained,
            )
            detector_owns_format = parser.owns_tool_format()
            should_try_parser = not is_required or detector_owns_format
            if should_try_parser and parser.has_tool_call(text):
                try:
                    text, call_info_list = parser.parse_non_stream(text)
                    if not call_info_list:
                        logger.warning(
                            "Tool call marker present but no complete call parsed "
                            "from %s output; dropping the incomplete call",
                            self.tool_call_parser,
                        )
                        logger.debug(
                            "Unparsed tool call output (%d chars): %r",
                            len(text),
                            text[:2000],
                        )
                        return ToolCallProcessingResult(None, text, finish_reason)

                    tool_calls = []
                    for index, call_info in enumerate(call_info_list):
                        tool_id = self._process_tool_call_id(
                            call_info, history_tool_calls_cnt
                        )
                        # Call ordinal, as in the streaming deltas;
                        # tool_index is the tool's position in the request.
                        tool_calls.append(
                            ToolCall(
                                id=tool_id,
                                index=index,
                                function=FunctionResponse(
                                    name=call_info.name,
                                    arguments=call_info.parameters,
                                ),
                            )
                        )
                    if finish_reason["type"] == "stop":
                        finish_reason["type"] = "tool_calls"
                        finish_reason["matched"] = None
                    return ToolCallProcessingResult(tool_calls, text, finish_reason)
                except Exception as e:
                    logger.error(f"Tool call parsing error: {e}")
                    return ToolCallProcessingResult(None, text, finish_reason)

            if is_required and detector_owns_format:
                logger.warning(
                    "Required tool call missing from %s output (%d chars)",
                    self.tool_call_parser,
                    len(text),
                )
                logger.debug("Unparsed required tool call output: %r", text[:2000])
                return ToolCallProcessingResult(None, text, finish_reason)

        # json_schema constraint → JSON array output for required/named
        if is_required:
            original_finish_type = finish_reason["type"]
            if finish_reason["type"] == "stop":
                finish_reason["type"] = "tool_calls"
                finish_reason["matched"] = None
            try:
                tool_call_data = orjson.loads(text)
                if isinstance(tool_call_data, dict):
                    tool_call_data = [tool_call_data]
                if not isinstance(tool_call_data, list):
                    raise ValueError(
                        "expected a JSON array of tool calls, got "
                        f"{type(tool_call_data).__name__}"
                    )
                if not all(
                    isinstance(tool, dict) and "name" in tool for tool in tool_call_data
                ):
                    raise ValueError(
                        "every tool call must be a JSON object with a 'name'"
                    )
                tool_calls = []
                for i, tool in enumerate(tool_call_data):
                    parameters = json.dumps(
                        tool.get("parameters", {}), ensure_ascii=False
                    )
                    call_info = ToolCallItem(
                        tool_index=i,
                        name=tool["name"],
                        parameters=parameters,
                    )
                    tool_id = self._process_tool_call_id(
                        call_info, history_tool_calls_cnt
                    )
                    tool_calls.append(
                        ToolCall(
                            id=tool_id,
                            index=i,
                            function=FunctionResponse(
                                name=tool["name"],
                                arguments=parameters,
                            ),
                        )
                    )
                return ToolCallProcessingResult(tool_calls, "", finish_reason)
            except Exception as e:
                logger.error(f"Tool call parsing error: {e}")
                logger.debug("Unparsed required tool call output: %r", text[:2000])
                finish_reason["type"] = original_finish_type
                return ToolCallProcessingResult(None, text, finish_reason)

        return ToolCallProcessingResult(None, text, finish_reason)

    def _process_streaming_logprobs(
        self,
        content: dict[str, Any],
        n_prev_token: int,
        total_output_logprobs: int,
    ) -> ChoiceLogprobs:
        """Process logprobs for streaming response"""
        output_token_logprobs = content["meta_info"]["output_token_logprobs"]
        output_top_logprobs = content["meta_info"].get("output_top_logprobs", [])
        if not get_serving().incremental_streaming_output:
            output_token_logprobs = output_token_logprobs[
                n_prev_token:total_output_logprobs
            ]
            output_top_logprobs = output_top_logprobs[
                n_prev_token:total_output_logprobs
            ]
        else:
            # Incremental events carry only unsent entries; top rows are placed
            # by their own segments onto the selected entries' positions.
            output_top_logprobs = self._align_incremental_top_logprobs(
                content["meta_info"], n_prev_token, len(output_token_logprobs)
            )
        token_logprobs = self._build_token_logprobs_from_raw(
            output_token_logprobs, output_top_logprobs
        )
        return ChoiceLogprobs(content=token_logprobs)

    # Events one choice may hold back waiting for logprob entries. Entries that
    # never arrive (positions without a selected logprob) must not stall the
    # stream; past this many held events they go out as MISSING_LOGPROB.
    _MAX_HELD_EVENTS = 32

    @classmethod
    def _hold_event_until_scored(
        cls, content: dict, index: int, held_events: dict[int, tuple[dict, int]]
    ) -> dict | None:
        """The event to process now, or None to hold it.

        An event whose ids are ahead of the engine's logprob entries
        (output_token_logprobs_length < completion_tokens) is held and merged
        into the next event of the choice, so its internal_content frames are
        built once their scores are known. A finished event always goes out.
        """
        held = held_events.pop(index, None)
        if held is not None:
            content = cls._merge_stream_events(held[0], content)
        count = (held[1] if held is not None else 0) + 1
        meta = content["meta_info"]
        lagging = (meta.get("output_token_logprobs_length") or 0) < (
            meta.get("completion_tokens") or 0
        )
        if lagging and meta.get("finish_reason") is None:
            if count < cls._MAX_HELD_EVENTS:
                held_events[index] = (content, count)
                return None
            logger.warning(
                "Logprob entries still behind token ids after %d events "
                "(rid=%s choice=%d); sending those positions without scores",
                count,
                meta.get("id"),
                index,
            )
        return content

    @staticmethod
    def _merge_stream_events(first: dict, second: dict) -> dict:
        """One event covering ``first`` then ``second`` of the same choice.

        Incremental events concatenate their deltas (text, output_ids, the
        sliced logprob lists and their position segments), as the tokenizer
        manager's backlog coalescing does; other fields come from ``second``.
        Non-incremental events are cumulative, so ``second`` covers both.
        """
        if not get_serving().incremental_streaming_output:
            return second
        merged = dict(second)
        merged["text"] = (first.get("text") or "") + (second.get("text") or "")
        merged["output_ids"] = list(first.get("output_ids") or []) + list(
            second.get("output_ids") or []
        )
        meta_first, meta = first["meta_info"], dict(second["meta_info"])
        for key in (
            "output_token_logprobs",
            "output_top_logprobs",
            "output_token_ids_logprobs",
            "output_token_sampling_mask",
            "output_token_sampling_logprobs",
        ):
            for name in (key, key + "_segments"):
                if name in meta_first or name in meta:
                    meta[name] = list(meta_first.get(name) or []) + list(
                        meta.get(name) or []
                    )
        if "output_ids_start" in meta_first:
            meta["output_ids_start"] = meta_first["output_ids_start"]
        merged["meta_info"] = meta
        return merged

    @staticmethod
    def _align_incremental_top_logprobs(
        meta_info: dict[str, Any], first_position: int, count: int
    ) -> list[Any]:
        """Top-logprob rows for the ``count`` selected entries an incremental
        event carries from ``first_position`` (the request's selected entries
        arrive in order). Each cumulative list has its own sent offset, so
        rows are matched by output position; a row not delivered yet is None.
        A row that arrives after its selected entry was sent is not resent.
        """
        rows = meta_info.get("output_top_logprobs") or []
        if not rows:
            return []
        segments = meta_info.get("output_top_logprobs_segments")
        if segments is None:
            return list(rows[:count])
        by_position = dict(place_event_values(rows, segments, first_position))
        return [by_position.get(first_position + i) for i in range(count)]

    def _process_reasoning_stream(
        self,
        index: int,
        delta: str,
        reasoning_parser_dict: dict[int, ReasoningParser],
        content: dict[str, Any],
        request: ChatCompletionRequest,
        finish_reason_type: str | None = None,
    ) -> tuple[str | None, str]:
        """Process reasoning content in streaming response"""
        if index not in reasoning_parser_dict:
            is_force_reasoning = (
                self.template_manager.force_reasoning
                or self._get_reasoning_from_request(request)
            )
            reasoning_parser_dict[index] = ReasoningParser(
                self.reasoning_parser,
                request.stream_reasoning,
                is_force_reasoning,
                request,
                tokenizer=self.tokenizer_manager.tokenizer,
                tool_call_parser_active=self._tool_call_parsing_active(request),
            )
        reasoning_parser = reasoning_parser_dict[index]
        reasoning_text, normal_text = reasoning_parser.parse_stream_chunk(delta)
        if finish_reason_type is not None and finish_reason_type != "abort":
            end_reasoning_text, end_normal_text = reasoning_parser.parse_stream_end()
            if end_reasoning_text:
                reasoning_text = (reasoning_text or "") + end_reasoning_text
            if end_normal_text:
                normal_text = (normal_text or "") + end_normal_text
        return reasoning_text, normal_text

    def _get_history_tool_calls_cnt(self, request: ChatCompletionRequest) -> int:
        """Counts the number of tool calls in the request's message history.

        NOTE: This method is only useful for models that include self-increasing
        history tool call idx in tool calls id, such as kimi-k2

        Args:
            request: The chat completion request object.

        Returns:
            The total number of tool calls in the history, or 0 if not applicable.
        """
        messages = getattr(request, "messages", [])
        idx = 0
        for msg in messages:
            if msg.role == "assistant":
                tool_calls = getattr(msg, "tool_calls", None)
                idx += len(list(tool_calls)) if tool_calls is not None else 0  # noqa
        return idx

    def _patch_reasoning_skip_special_tokens(
        self, request: ChatCompletionRequest
    ) -> None:
        """Keep parser-specific reasoning markers in the decoded text.

        Some reasoning parsers rely on special-token delimiters that would be
        removed during detokenization when ``skip_special_tokens=True``.
        """
        if self.reasoning_parser == "apertus2509":
            request.skip_special_tokens = False
        if self.reasoning_parser == "kimi_k3" or self.chat_encoding_spec == "kimi_k3":
            request.skip_special_tokens = False
        if self.reasoning_parser == "xing4_0":
            request.skip_special_tokens = False

        if (
            self.reasoning_parser in ["mistral"]
            and request.reasoning_effort is not None
            and request.reasoning_effort != "none"
        ):
            request.skip_special_tokens = False
        elif self.reasoning_parser == "inkling":
            request.skip_special_tokens = False
        elif self.reasoning_parser == "muse":
            request.skip_special_tokens = False

    def supports_native_reasoning_history(self) -> bool:
        """Whether the chat encoder or template takes history as ``reasoning_content``
        rather than via :meth:`wrap_reasoning_history`; see
        :func:`chat_encoding.spec_owns_reasoning_history` for why.
        """
        return chat_encoding.spec_owns_reasoning_history(self.chat_encoding_spec) or (
            isinstance(self._reasoning_detector, ResponseTemplateReasoningDetector)
            and self.template_manager.chat_template_name is None
            and self._template_reads_reasoning_content
        )

    def wrap_reasoning_history(self, reasoning_text: str) -> str:
        """Wrap prior-turn reasoning in the detector's own start/end tokens.

        Pulling the delimiters from the detector keeps adapters in lockstep
        with any future parser that ships non-``<think>`` markers — Mistral's
        ``[THINK]``, Gemma4's ``think_start_self_label = "thought\\n"``, etc.
        Falling back to a plain string is unsafe: it would let prior
        thinking text reach a non-reasoning model as ordinary assistant
        content, so the caller must surface this state, not paper over it.
        """
        if self._reasoning_detector is None:
            raise ValueError(
                "Cannot rewrap thinking history: no reasoning detector is "
                "configured for this model"
            )
        d = self._reasoning_detector
        return (
            f"{d.think_start_token}{d.think_start_self_label}"
            f"{reasoning_text}\n{d.think_end_token}"
        )

    def _reasoning_default_mode(self) -> str | None:
        if self._reasoning_detector is None:
            return None
        return self._reasoning_detector.reasoning_default

    def _get_reasoning_toggle_param(self) -> str | None:
        """Resolve the chat-template kwarg that toggles reasoning, if any."""
        config = self.template_manager.reasoning_config
        if config is not None:
            return config.toggle_param

        mode = self._reasoning_default_mode()
        if mode in ("thinking", "enable_thinking"):
            return mode
        if mode in ("explicit_thinking", "explicit_enable_thinking"):
            return mode.replace("explicit_", "")
        return None

    def apply_reasoning_enabled(
        self, request: ChatCompletionRequest, enabled: bool
    ) -> None:
        """Force the request into the requested reasoning-on/off mode.

        Mirrors the read-side logic in ``_get_reasoning_from_request``;
        the two must stay in sync. Always-on models cannot be disabled,
        so explicit ``enabled=False`` raises rather than silently leaving
        reasoning on.
        """
        if not self.reasoning_parser:
            if enabled:
                raise ValueError(
                    "Anthropic thinking is not supported for models without "
                    "a reasoning parser"
                )
            return

        if self.reasoning_parser == "hunyuan":
            config = self.template_manager.reasoning_config
            if config is not None and config.special_case == "hunyuan_effort":
                request.reasoning_effort = "high" if enabled else "no_think"
            else:
                request.reasoning_effort = "medium" if enabled else "no_think"
            return

        if self.reasoning_parser == "flint":
            if not enabled:
                raise ValueError(
                    "Reasoning parser 'flint' has no thinking toggle and cannot "
                    "be disabled via Anthropic thinking"
                )
            return

        if self.reasoning_parser == "iquest_q1":
            request.chat_template_kwargs = {
                **(request.chat_template_kwargs or {}),
                "thinking": enabled,
                "enable_thinking": enabled,
            }
            return

        if self.reasoning_parser == "inkling":
            # Effort-conditioned, not toggled: "none" (0.0) is the off switch.
            if not enabled:
                request.reasoning_effort = "none"
                return

        config = self.template_manager.reasoning_config
        is_mistral = (config is not None and config.special_case == "mistral") or (
            config is None and self._reasoning_default_mode() == "mistral"
        )
        if is_mistral:
            request.reasoning_effort = "medium" if enabled else "none"
            return

        is_always_on = (config is not None and config.special_case == "always") or (
            config is None and self._reasoning_default_mode() == "always"
        )
        if is_always_on:
            if not enabled:
                raise ValueError(
                    f"Reasoning parser '{self.reasoning_parser}' is always-on "
                    f"and cannot be disabled via Anthropic thinking"
                )
            return

        toggle_param = self._get_reasoning_toggle_param()
        # The read side (``_get_reasoning_from_request``) returns False
        # whenever ``config.toggle_param is None`` OR
        # ``config.default_enabled is None``. The write side must mirror
        # both conditions: if ``default_enabled`` is unset we cannot
        # actually honor an ``enabled=True`` request even when the toggle
        # name itself is resolvable, so writing the kwarg would set up the
        # template to emit reasoning tokens while the parser ignores them
        # (literal ``<think>`` markers leak into the assistant text).
        config = self.template_manager.reasoning_config
        read_side_supported = toggle_param is not None and (
            config is None or config.default_enabled is not None
        )
        if not read_side_supported:
            if not enabled:
                return
            raise ValueError(
                f"Anthropic thinking is not supported for reasoning parser "
                f"'{self.reasoning_parser}'"
            )

        chat_template_kwargs = dict(request.chat_template_kwargs or {})
        chat_template_kwargs[toggle_param] = enabled
        request.chat_template_kwargs = chat_template_kwargs

    def _thinking_requested(self, request: ChatCompletionRequest) -> bool:
        return (request.chat_template_kwargs or {}).get(
            "thinking", envs.SGLANG_DEFAULT_THINKING.get()
        )

    def _get_reasoning_from_request(self, request: ChatCompletionRequest) -> bool:
        """Determine whether reasoning mode should be enabled for this request.

        NOTE: This is predefined based on model's chat template
        """
        if not self.reasoning_parser:
            return False

        if self.chat_encoding_spec == "kimi_k3" and _kimi_k3_partial_opens_response(
            request
        ):
            return False

        if self.reasoning_parser == "iquest_q1":
            return IQuestQ1ReasoningDetector.thinking_enabled(
                request.chat_template_kwargs or {}
            )

        if self.reasoning_parser == "minimax-m3":
            # M3 template prefills <mm:think> for thinking_mode=enabled, so it never
            # appears in output and reasoning must be forced. Mirrors reasoning_parser.py.
            return (request.chat_template_kwargs or {}).get(
                "thinking_mode"
            ) == "enabled"

        if self.reasoning_parser == "hunyuan":
            config = self.template_manager.reasoning_config
            if config is not None and config.special_case == "hunyuan_effort":
                return request.reasoning_effort not in ("none", "no_think")
            # Hy3-preview template emits no <think> when reasoning_effort is
            # "no_think" / "none" / unset; forcing reasoning would route all
            # output into reasoning_content.
            return request.reasoning_effort not in (None, "none", "no_think")

        config = self.template_manager.reasoning_config
        if config is None:
            # Fallback to parser-level defaults when template toggle config
            # cannot be inferred (e.g., parser-only <think> templates).
            mode = (
                self._reasoning_detector.reasoning_default
                if self._reasoning_detector is not None
                else None
            )
            if mode is None:
                return False
            if mode == "always":
                return True
            if mode == "mistral":
                return (
                    request.reasoning_effort is not None
                    and request.reasoning_effort != "none"
                )
            if mode in ("thinking", "enable_thinking"):
                return (
                    not request.chat_template_kwargs
                    or request.chat_template_kwargs.get(mode) is not False
                )
            if mode in ("explicit_thinking", "explicit_enable_thinking"):
                toggle = mode.replace("explicit_", "")
                return (
                    request.chat_template_kwargs is not None
                    and request.chat_template_kwargs.get(toggle) is True
                )
            logger.warning(
                "Unknown reasoning_default mode '%s', defaulting to reasoning disabled",
                mode,
            )
            return False

        if config.special_case == "always":
            return True

        if config.special_case == "mistral":
            return (
                request.reasoning_effort is not None
                and request.reasoning_effort != "none"
            )

        if config.toggle_param is None or config.default_enabled is None:
            return False

        if config.default_enabled:
            return (
                not request.chat_template_kwargs
                or request.chat_template_kwargs.get(config.toggle_param) is not False
            )
        return (
            request.chat_template_kwargs is not None
            and request.chat_template_kwargs.get(config.toggle_param) is True
        )

    async def _process_tool_call_stream(
        self,
        index: int,
        delta: str,
        parser_dict: dict[int, FunctionCallParser],
        content: dict[str, Any],
        request: ChatCompletionRequest,
        has_tool_calls: dict[int, bool],
        created: int,
        continuous_usage_stats: bool = False,
        flush: bool = False,
        internal_content: Optional[List[Dict[str, Any]]] = None,
        token_provenance: KimiTokenProvenance | None = None,
        replay_chars: int = 0,
        logprobs: dict | None = None,
        logprobs_object_required: bool = False,
        standard_logprobs: KimiStandardLogprobs | None = None,
        internal_requested: bool = False,
    ):
        """Process tool calls in streaming response.

        With flush=True (the terminal delta), the parser also drains text it
        held back waiting for a marker that can no longer arrive.

        ``logprobs`` (this step's choices[].logprobs) rides on the first frame
        yielded, normal text or tool call; with no frame they stay with the
        caller. With ``logprobs_object_required`` every later frame, including
        a tool call's argument continuation, carries ``{"content": []}``.

        K3 (``token_provenance`` or ``standard_logprobs`` set): each fragment's
        frame carries the standard entries up to its last token (_k3_frame).
        A slot-open frame and its argument continuation share one fragment;
        the entries ride on the slot-open frame, the continuation carries
        ``{"content": []}``. internal_content only with ``internal_requested``.

        K3 token provenance follows each parser fragment's original XTML source,
        including characters transformed into JSON syntax.
        """
        effective_tools = self._effective_tools(request)
        if index not in parser_dict:
            is_required = request.tool_choice == "required" or isinstance(
                request.tool_choice, ToolChoice
            )
            constrained = grammar_holds_calls(
                request._response_parser_tool_grammar,
                request._response_parser_grammar_start,
            )
            # For required/named tool choice: use JsonArrayParser when the
            # constrained output is plain JSON (detector doesn't support
            # structural_tag or no parser configured). Use FunctionCallParser
            # only when the detector supports structural_tag and will produce
            # native format output.
            if is_required:
                use_native_parser = False
                if self.tool_call_parser:
                    probe = FunctionCallParser(
                        tools=effective_tools,
                        tool_call_parser=self.tool_call_parser,
                        tokenizer=self.tokenizer_manager.tokenizer,
                        tool_choice=request.tool_choice,
                        prefix=request._response_parser_prefix,
                        constrained=constrained,
                    )
                    use_native_parser = probe.owns_tool_format()
                if use_native_parser:
                    parser_dict[index] = probe
                else:
                    parser_dict[index] = JsonArrayParser()
            else:
                parser_dict[index] = FunctionCallParser(
                    tools=effective_tools,
                    tool_call_parser=self.tool_call_parser,
                    tokenizer=self.tokenizer_manager.tokenizer,
                    prefix=request._response_parser_prefix,
                    constrained=constrained,
                )

        parser = parser_dict[index]

        # Handle both FunctionCallParser and JsonArrayParser
        if isinstance(parser, JsonArrayParser):
            result = parser.parse_streaming_increment(delta, effective_tools)
            normal_text, calls = result.normal_text, result.calls
            if flush:
                end = parser.finish(effective_tools)
                normal_text = (normal_text or "") + end.normal_text
                calls = list(calls) + end.calls
        else:
            normal_text, calls = parser.parse_stream_chunk(delta)
            if flush:
                end_text, end_calls = parser.parse_stream_end()
                normal_text = (normal_text or "") + end_text
                calls = list(calls) + end_calls

        pending_logprobs = logprobs

        def take_frame_logprobs() -> ChoiceLogprobs | None:
            nonlocal pending_logprobs
            frame_logprobs = self._frame_logprobs(
                pending_logprobs, object_required=logprobs_object_required
            )
            pending_logprobs = None
            if frame_logprobs is None:
                return None
            return ChoiceLogprobs.model_validate(frame_logprobs)

        k3_frames = token_provenance is not None or standard_logprobs is not None

        # Yield normal text
        if normal_text:
            if k3_frames:
                text_internal, text_logprobs = self._k3_frame(
                    token_provenance,
                    standard_logprobs,
                    internal_requested,
                    normal_text,
                    text=True,
                    replay_chars=replay_chars,
                )
                text_logprobs = (
                    ChoiceLogprobs.model_validate(text_logprobs)
                    if text_logprobs is not None
                    else None
                )
            else:
                text_internal = internal_content
                text_logprobs = take_frame_logprobs()
            choice_data = ChatCompletionResponseStreamChoice(
                omit_null_logprobs=self.chat_encoding_spec == "kimi_k3",
                index=index,
                delta=DeltaMessage(content=normal_text),
                logprobs=text_logprobs,
                internal_content=text_internal,
                finish_reason=None,
            )
            chunk = ChatCompletionStreamResponse(
                id=self._wire_id(request, content["meta_info"]["id"]),
                created=created,
                choices=[choice_data],
                model=request.model,
            )

            # Add usage stats if continuous_usage_stats is enabled
            if continuous_usage_stats:
                prompt_tokens = self._reported_prompt_tokens(content["meta_info"])
                completion_tokens = content["meta_info"].get("completion_tokens", 0)
                reasoning_tokens = content["meta_info"].get("reasoning_tokens", 0)
                chunk.usage = UsageProcessor.calculate_token_usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    reasoning_tokens=reasoning_tokens,
                    cached_tokens=self._continuous_usage_cached_details(content),
                    cache_usage=content["meta_info"].get("cache_usage"),
                )

            yield f"data: {chunk.model_dump_json()}\n\n"

        # Yield tool calls
        history_tool_calls_cnt = self._get_history_tool_calls_cnt(request)
        for call_item in calls:
            # Mark that this choice has tool calls
            has_tool_calls[index] = True

            call_internal = internal_content
            call_logprobs = None
            if k3_frames:
                if call_item.source_text is None:
                    if internal_requested or standard_logprobs is None:
                        raise ValueError("K3 tool delta has no original token source")
                    standard_logprobs.degrade("K3 tool delta has no token source")
                call_internal, call_logprobs = self._k3_frame(
                    token_provenance,
                    standard_logprobs,
                    internal_requested,
                    call_item.source_text or "",
                )
            # The argument continuation repeats the slot-open frame's generated
            # tokens, but not the prompt prefix that led it.
            continuation_internal = call_internal
            prefix_len = (
                token_provenance.last_prefix_len if token_provenance is not None else 0
            )
            if k3_frames and call_internal and prefix_len:
                continuation_internal = [
                    {key: value[prefix_len:] for key, value in entry.items()}
                    for entry in call_internal
                ]

            # Tool call ID should be generated only once per tool call
            if call_item.name:
                # First chunk: include ID and function name
                tool_call_id = self._process_tool_call_id(
                    call_item, history_tool_calls_cnt
                )
                function_name = call_item.name
            else:
                # Subsequent chunks: null ID and name for argument deltas
                tool_call_id = None
                function_name = None

            # K3 streaming format: the first chunk only opens the slot
            # (index+id+type+name+arguments=""); any initial arguments the
            # parser already extracted go into an immediate continuation chunk
            # (index + function.arguments only). A first chunk carrying data is
            # a spec-called-out anti-pattern clients must special-case.
            tool_call_deltas = []
            if function_name is not None:
                tool_call_deltas.append(
                    ToolCall(
                        id=tool_call_id,
                        index=call_item.tool_index,
                        function=FunctionResponse(name=function_name, arguments=""),
                    )
                )
                if call_item.parameters:
                    tool_call_deltas.append(
                        ToolCall(
                            index=call_item.tool_index,
                            function=FunctionResponse(arguments=call_item.parameters),
                        )
                    )
            else:
                tool_call_deltas.append(
                    ToolCall(
                        index=call_item.tool_index,
                        function=FunctionResponse(arguments=call_item.parameters),
                    )
                )

            for delta_index, tool_call in enumerate(tool_call_deltas):
                if not k3_frames:
                    frame_logprobs = take_frame_logprobs()
                elif standard_logprobs is None:
                    frame_logprobs = None
                else:
                    frame_logprobs = ChoiceLogprobs.model_validate(
                        call_logprobs if delta_index == 0 else {"content": []}
                    )
                choice_data = ChatCompletionResponseStreamChoice(
                    omit_null_logprobs=self.chat_encoding_spec == "kimi_k3",
                    index=index,
                    delta=DeltaMessage(tool_calls=[tool_call]),
                    logprobs=frame_logprobs,
                    internal_content=(
                        call_internal if delta_index == 0 else continuation_internal
                    ),
                    finish_reason=None,
                )
                chunk = ChatCompletionStreamResponse(
                    id=self._wire_id(request, content["meta_info"]["id"]),
                    created=created,
                    choices=[choice_data],
                    model=request.model,
                )

                # Add usage stats if continuous_usage_stats is enabled
                if continuous_usage_stats:
                    prompt_tokens = self._reported_prompt_tokens(content["meta_info"])
                    completion_tokens = content["meta_info"].get("completion_tokens", 0)
                    reasoning_tokens = content["meta_info"].get("reasoning_tokens", 0)
                    chunk.usage = UsageProcessor.calculate_token_usage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        reasoning_tokens=reasoning_tokens,
                        cached_tokens=self._continuous_usage_cached_details(content),
                        cache_usage=content["meta_info"].get("cache_usage"),
                    )

                yield f"data: {chunk.model_dump_json()}\n\n"

    def _check_for_unstreamed_tool_args(
        self,
        parser: FunctionCallParser | JsonArrayParser,
        content: dict[str, Any],
        request: ChatCompletionRequest,
        index: int,
        created: int,
        internal_content: list[dict[str, Any]] | None = None,
        logprobs: dict | None = None,
    ) -> str | None:
        """
        Check for any remaining tool call arguments that need to be streamed
        when generation finishes. This ensures tool calls are properly completed
        even if the model generates the final arguments in the last chunk.
        """
        # Get the detector - either from FunctionCallParser or directly if json detector
        detector = parser.detector if hasattr(parser, "detector") else parser

        # Only check if we have tool calls and the detector has tracked data
        if (
            not hasattr(detector, "prev_tool_call_arr")
            or not detector.prev_tool_call_arr
        ):
            return None

        if (
            not hasattr(detector, "streamed_args_for_tool")
            or not detector.streamed_args_for_tool
        ):
            return None

        # Get the last tool call that was being processed
        tool_index = len(detector.prev_tool_call_arr) - 1
        if tool_index < 0 or tool_index >= len(detector.streamed_args_for_tool):
            return None
        if tool_index in _incomplete_tool_call_indices(parser):
            return None

        # Get expected vs actual arguments
        expected_args = detector.prev_tool_call_arr[tool_index].get("arguments", {})
        if isinstance(expected_args, str):
            expected_call = expected_args
        else:
            expected_call = json.dumps(expected_args, ensure_ascii=False)
        actual_call = detector.streamed_args_for_tool[tool_index]

        # Check if there are remaining arguments to send
        remaining_call = (
            expected_call[len(actual_call) :]
            if expected_call.startswith(actual_call)
            else ""
        )

        if remaining_call:
            # Create tool call chunk with remaining arguments
            tool_call = ToolCall(
                id=None,  # No ID for argument deltas
                index=tool_index,
                function=FunctionResponse(
                    name=None,  # No name for argument deltas
                    arguments=remaining_call,
                ),
            )

            choice_data = ChatCompletionResponseStreamChoice(
                omit_null_logprobs=self.chat_encoding_spec == "kimi_k3",
                index=index,
                delta=DeltaMessage(tool_calls=[tool_call]),
                logprobs=(
                    ChoiceLogprobs.model_validate(logprobs)
                    if logprobs is not None
                    else None
                ),
                internal_content=internal_content,
                finish_reason=None,  # Don't send finish_reason with this chunk
            )

            chunk = ChatCompletionStreamResponse(
                id=self._wire_id(request, content["meta_info"]["id"]),
                created=created,
                choices=[choice_data],
                model=request.model,
            )

            return f"data: {chunk.model_dump_json()}\n\n"

        return None
