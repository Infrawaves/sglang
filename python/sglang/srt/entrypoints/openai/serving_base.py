from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, List, Optional, Tuple, Union

import meteorjson
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from sglang.srt.constants import routing_key_from_headers
from sglang.srt.entrypoints.openai.encoding_dsv32 import DS32EncodingError
from sglang.srt.entrypoints.openai.protocol import ErrorResponse, OpenAIServingRequest
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.observability.req_time_stats import monotonic_time
from sglang.srt.runtime_context import get_observability, get_serving
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.json_response import ORJSONResponse

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__name__)


def warn_if_slow_preprocessing(
    what: str, elapsed_s: float, request: Any, **details: Any
) -> None:
    """WARNING when a preprocessing step that competes with the tokenizer
    worker's event loop took at least SGLANG_LOG_SLOW_PREPROCESSING_MS: while it
    runs, every stream served by this worker waits for its next token."""
    threshold_ms = envs.SGLANG_LOG_SLOW_PREPROCESSING_MS.get()
    elapsed_ms = elapsed_s * 1000
    if threshold_ms <= 0 or elapsed_ms < threshold_ms:
        return
    logger.warning(
        "Slow request %s: %.0f ms (rid=%s%s)",
        what,
        elapsed_ms,
        getattr(request, "rid", None),
        "".join(f", {name}={value}" for name, value in details.items()),
    )


def request_chat_template_error(
    chat_template_kwargs: Optional[dict],
    default_chat_template_kwargs: Optional[dict],
) -> Optional[str]:
    """Why a request's ``chat_template_kwargs`` may not be rendered, or None.

    ``apply_chat_template`` compiles a ``chat_template`` kwarg in place of the
    server's template, so a request may carry the key only when the server runs
    with --trust-request-chat-template, or with the value
    --default-chat-template-kwargs sets: the server merges that value into
    requests itself, and it renders nothing new. Every route that merges
    request kwargs into render kwargs calls this first.
    """
    if not chat_template_kwargs or "chat_template" not in chat_template_kwargs:
        return None
    defaults = default_chat_template_kwargs or {}
    if (
        "chat_template" in defaults
        and chat_template_kwargs["chat_template"] == defaults["chat_template"]
    ):
        return None
    if get_serving().trust_request_chat_template:
        return None
    return (
        "Request-supplied chat_template is not allowed. Start the server "
        "with --trust-request-chat-template to permit it."
    )


# Base class for specific endpoint handlers
class OpenAIServingBase(ABC):
    """Abstract base class for OpenAI endpoint handlers"""

    # Only this fixed classification may survive redaction on the worker hop.
    _DECODE_FAILURE_HEADER = "x-sgl-decode-failure"

    # Whether _convert_to_internal_request may run in a process-mode request
    # preprocessor child (SGLANG_REQUEST_PREPROCESSOR_MODE=process). Opt in only
    # if the conversion reads no handler state beyond what the constructor builds
    # from (tokenizer_manager, template_manager), reads only the headers of
    # raw_request, and returns picklable results.
    supports_process_preprocessing = False

    def __init__(self, tokenizer_manager: TokenizerManager):
        self.tokenizer_manager = tokenizer_manager
        self.allowed_custom_labels = (
            set(get_observability().tokenizer_metrics_allowed_custom_labels)
            if isinstance(self.tokenizer_manager.server_args, ServerArgs)
            and get_observability().tokenizer_metrics_allowed_custom_labels
            else None
        )

    def _parse_model_parameter(self, model: str) -> Tuple[str, Optional[str]]:
        """Parse 'base-model:adapter-name' syntax to extract LoRA adapter.

        Returns (base_model, adapter_name), preserving an exact served model
        name even when it contains colons (e.g. an object-storage URI).
        """
        if ":" not in model:
            return model, None

        served_model_name = self.tokenizer_manager.served_model_name
        if model == served_model_name:
            return model, None

        # Match the full served name before splitting URI schemes like s3://.
        if model.startswith(f"{served_model_name}:"):
            base_model = served_model_name
            adapter_name = model[len(served_model_name) + 1 :]
        else:
            base_model, adapter_name = model.split(":", 1)

        return base_model.strip(), adapter_name.strip() or None

    def _resolve_lora_path(
        self,
        request_model: str,
        explicit_lora_path: Optional[Union[str, List[Optional[str]]]],
    ) -> Optional[Union[str, List[Optional[str]]]]:
        """Resolve LoRA adapter with priority: model parameter > explicit lora_path.

        Returns adapter name or None. Supports both single values and lists (batches).
        """
        _, adapter_from_model = self._parse_model_parameter(request_model)

        # Model parameter adapter takes precedence
        if adapter_from_model is not None:
            return adapter_from_model

        # Fall back to explicit lora_path
        return explicit_lora_path

    async def handle_request(
        self, request: OpenAIServingRequest, raw_request: Request
    ) -> Union[Any, StreamingResponse, ErrorResponse]:
        """Handle the specific request type with common pattern
        If you want to override this method, you should be careful to record the validation time.
        """
        received_time = monotonic_time()

        try:
            # Validate request
            error_msg = self._validate_request(request)
            if not error_msg:
                error_msg = await self._validate_request_async(request, raw_request)
            if error_msg:
                return self.create_error_response(error_msg)

            # Log the raw OpenAI request payload before conversion to tokenized form.
            request_logger = self.tokenizer_manager.request_logger
            if request_logger.log_requests and request_logger.log_requests_level >= 2:
                request_logger.log_openai_received_request(request, request=raw_request)

            # Chat template rendering and tokenization can block the event loop.
            adapted_request, processed_request = await self._run_request_conversion(
                request, raw_request
            )

            if isinstance(adapted_request, (GenerateReqInput, EmbeddingReqInput)):
                # Only set timing fields if adapted_request supports them
                adapted_request.received_time = received_time

            if (
                raw_request is not None
                and isinstance(adapted_request, GenerateReqInput)
                and adapted_request.cache_ttl_seconds is not None
                and isinstance(adapted_request.cache_user_id, str)
                and adapted_request.cache_user_id.strip()
            ):
                # API conversion may run in a child process. Publish its user
                # identity on the parent's trusted request state so the manager
                # can distinguish it from fields in a raw /generate body.
                raw_request.state.cache_identity = adapted_request.cache_user_id

            # Note(Xinyuan): raw_request below is only used for detecting the connection of the client
            if hasattr(request, "stream") and request.stream:
                return await self._handle_streaming_request(
                    adapted_request, processed_request, raw_request
                )
            else:
                return await self._handle_non_streaming_request(
                    adapted_request, processed_request, raw_request
                )
        except HTTPException as e:
            response = self.create_error_response(
                message=e.detail, err_type=str(e.status_code), status_code=e.status_code
            )
            if (
                e.status_code == 500
                and e.headers
                and e.headers.get(self._DECODE_FAILURE_HEADER) == "kv-transfer"
            ):
                response.headers[self._DECODE_FAILURE_HEADER] = "kv-transfer"
            return response
        except ValueError as e:
            return self.create_error_response(
                message=str(e),
                err_type="BadRequest",
                status_code=400,
            )
        except DS32EncodingError as e:
            logger.info(f"DS32EncodingError: {e}")
            return self.create_error_response(
                message=str(e),
                err_type="BadRequest",
                status_code=400,
            )
        except Exception as e:
            logger.exception(f"Error in request: {e}")
            return self.create_error_response(
                message=f"Internal server error: {str(e)}",
                err_type="InternalServerError",
                status_code=500,
            )

    async def _run_request_conversion(self, request, raw_request):
        """_convert_to_internal_request off the event loop: in a preprocessor
        child process when one is running and this handler opted in, otherwise
        on the tokenizer manager's preprocessing thread."""
        preprocessor = self.tokenizer_manager.process_request_preprocessor
        if preprocessor is not None:
            converted = await preprocessor.convert(self, request, raw_request)
            if converted is not None:
                return converted

        def convert_timed():
            # Timed inside the thread so that queueing behind other requests'
            # conversions is not counted; while this runs it holds the GIL for
            # most of the time, starving the event loop.
            started = monotonic_time()
            converted = self._convert_to_internal_request(request, raw_request)
            return converted, monotonic_time() - started

        converted, elapsed_s = await self.tokenizer_manager.run_in_request_preprocessor(
            convert_timed
        )
        warn_if_slow_preprocessing(
            "conversion on the in-process thread", elapsed_s, request
        )
        return converted

    @abstractmethod
    def _request_id_prefix(self) -> str:
        """Generate request ID based on request type"""
        pass

    @abstractmethod
    def _convert_to_internal_request(
        self,
        request: OpenAIServingRequest,
        raw_request: Request = None,
    ) -> tuple[GenerateReqInput, OpenAIServingRequest]:
        """Convert OpenAI request to internal format"""
        pass

    async def _handle_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: OpenAIServingRequest,
        raw_request: Request,
    ) -> Union[StreamingResponse, ErrorResponse, ORJSONResponse]:
        """Handle streaming request

        Override this method in child classes that support streaming requests.
        """
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support streaming requests",
            err_type="NotImplementedError",
            status_code=501,
        )

    async def _handle_non_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: OpenAIServingRequest,
        raw_request: Request,
    ) -> Union[Any, ErrorResponse, ORJSONResponse]:
        """Handle non-streaming request

        Override this method in child classes that support non-streaming requests.
        """
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support non-streaming requests",
            err_type="NotImplementedError",
            status_code=501,
        )

    def _validate_request(self, _: OpenAIServingRequest) -> Optional[str]:
        """Validate request"""
        pass

    async def _validate_request_async(
        self, request: OpenAIServingRequest, raw_request: Optional[Request] = None
    ) -> Optional[str]:
        return None

    def _top_logprobs_error(self, field: str, value: Optional[int]) -> Optional[str]:
        vocab_size = self.tokenizer_manager.model_config.vocab_size
        if value is not None and not 0 <= value <= vocab_size:
            return f"{field} must be in [0, {vocab_size}], got {value}."
        return None

    def create_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
        param: Optional[str] = None,
    ) -> ORJSONResponse:
        """Create an error response"""
        # TODO: remove fastapi dependency in openai and move response handling to the entrypoint
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=param,
            code=status_code,
        )
        return ORJSONResponse(content=error.model_dump(), status_code=status_code)

    def create_streaming_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
    ) -> str:
        """Create a streaming error response"""
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=None,
            code=status_code,
        )
        return json.dumps({"error": error.model_dump()})

    def extract_custom_labels(self, raw_request):
        if (
            not self.allowed_custom_labels
            or not get_observability().tokenizer_metrics_custom_labels_header
        ):
            return None

        custom_labels = None
        header = get_observability().tokenizer_metrics_custom_labels_header
        try:
            raw_labels = (
                meteorjson.loads(raw_request.headers.get(header))
                if raw_request and raw_request.headers.get(header)
                else None
            )
        except json.JSONDecodeError as e:
            logger.exception(f"Error in request: {e}")
            raw_labels = None

        if isinstance(raw_labels, dict):
            custom_labels = {
                label: value
                for label, value in raw_labels.items()
                if label in self.allowed_custom_labels
            }
        return custom_labels

    def extract_routing_key(self, raw_request):
        if raw_request is None:
            return None
        return routing_key_from_headers(raw_request.headers)

    def extract_routed_dp_rank_from_header(
        self, raw_request: Request, body_routed_dp_rank: Optional[int] = None
    ) -> Optional[int]:
        """Extract routed_dp_rank from HTTP header, with higher priority than routed_dp_rank in body.

        Header name: X-Data-Parallel-Rank (case-insensitive in HTTP/1.1/2)
        """
        if raw_request is None:
            return body_routed_dp_rank

        header_value = raw_request.headers.get("x-data-parallel-rank")
        if header_value is not None:
            try:
                header_dp_rank = int(header_value)
                if (
                    body_routed_dp_rank is not None
                    and header_dp_rank != body_routed_dp_rank
                ):
                    logger.debug(
                        f"X-Data-Parallel-Rank header ({header_dp_rank}) overrides "
                        f"body routed_dp_rank ({body_routed_dp_rank})"
                    )
                return header_dp_rank
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid X-Data-Parallel-Rank header: must be an integer, got '{header_value}'",
                )

        return body_routed_dp_rank
