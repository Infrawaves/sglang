"""Tests for the process-mode request preprocessor (SGLANG_REQUEST_PREPROCESSOR_MODE=process)."""

import asyncio
import errno
import functools
import json
import os
import re
import shutil
import signal
import tempfile
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from fastapi import HTTPException  # noqa: E402
from starlette.datastructures import Headers  # noqa: E402

from sglang.srt.entrypoints.openai.protocol import (  # noqa: E402
    ChatCompletionRequest,
    MessageProcessingResult,
    ResponsesRequest,
)
from sglang.srt.entrypoints.openai.serving_base import (  # noqa: E402
    warn_if_slow_preprocessing,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat  # noqa: E402
from sglang.srt.entrypoints.openai.serving_responses import (  # noqa: E402
    OpenAIServingResponses,
)
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.function_call.kimi_k3_tool_schema import (  # noqa: E402
    KimiK3ToolSchemaInternalError,
)
from sglang.srt.managers import process_request_preprocessor as prp  # noqa: E402
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_READY_TIMEOUT_S = 120


def _chat_request(n_msgs=2, content="hello world", **kwargs) -> ChatCompletionRequest:
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"{i} {content}"}
        for i in range(n_msgs)
    ]
    messages[-1]["role"] = "user"
    return ChatCompletionRequest(
        model="tiny", messages=messages, max_tokens=16, stream=True, **kwargs
    )


class _RawRequest:
    def __init__(self, headers, client=("10.0.0.1", 1234)):
        self.headers = Headers(headers=headers)
        self.client = client


# ----------------------------------------------------------------------------
# Handlers used by the end-to-end tests. Module level so spawned children can
# import them by reference.
# ----------------------------------------------------------------------------


class ClientReadingServingChat(OpenAIServingChat):
    """Reads raw_request.client, which a preprocessor child does not have."""

    def _convert_to_internal_request(self, request, raw_request=None):
        _ = raw_request.client
        return super()._convert_to_internal_request(request, raw_request)


_GIL_PATTERN = re.compile(r" ?\w+| ?[^\s\w]+|\s+")


@functools.lru_cache(maxsize=1)
def _gil_text() -> str:
    return " ".join(f"w{i % 9973}x{i % 7}" for i in range(2_000_000))


def _hold_gil() -> None:
    # One long C call that keeps the GIL (~100+ ms), like a pre-tokenizer regex
    # over a long prompt.
    _GIL_PATTERN.findall(_gil_text())


class GilHeavyServingChat(OpenAIServingChat):
    def _process_messages(
        self, request, is_multimodal, *, output_constrained=False, prompt_only=False
    ):
        _hold_gil()
        return super()._process_messages(
            request=request,
            is_multimodal=is_multimodal,
            output_constrained=output_constrained,
            prompt_only=prompt_only,
        )


class CtkMutatingServingChat(OpenAIServingChat):
    def __init__(self, tokenizer_manager, template_manager):
        super().__init__(
            tokenizer_manager=tokenizer_manager, template_manager=template_manager
        )
        self.default_chat_template_kwargs = {"server_default": "from_child"}


class ErrorRaisingServingChat(OpenAIServingChat):
    def _process_messages(
        self, request, is_multimodal, *, output_constrained=False, prompt_only=False
    ):
        if (request.chat_template_kwargs or {}).get("chained_error"):
            raise ValueError("outer child failure") from ValueError("inner detail")
        raise ValueError("synthetic child failure")


class MultimodalOpenAIServingChat(OpenAIServingChat):
    def __init__(self, tokenizer_manager, template_manager):
        super().__init__(
            tokenizer_manager=tokenizer_manager, template_manager=template_manager
        )
        self.template_manager = SimpleNamespace(
            chat_template_name=template_manager.chat_template_name,
            completion_template_name=template_manager.completion_template_name,
            jinja_template_content_format="openai",
            reasoning_config=template_manager.reasoning_config,
            force_reasoning=template_manager.force_reasoning,
            jinja_template_may_reorder_tool_results=template_manager.jinja_template_may_reorder_tool_results,
            python_chat_template=template_manager.python_chat_template,
        )


class K3ToolServingChat(OpenAIServingChat):
    """Use the K3 tool grammar with this fixture's tiny Llama tokenizer."""

    def __init__(self, tokenizer_manager, template_manager):
        super().__init__(tokenizer_manager, template_manager)
        self.tool_call_parser = "kimi_k3"


class FailingTokenizerManager(TokenizerManager):
    @classmethod
    def create_for_request_preprocessing(cls, server_args):
        raise RuntimeError("tokenizer unavailable in this test")


# ----------------------------------------------------------------------------
# Helpers without processes
# ----------------------------------------------------------------------------


class TestHelpers(CustomTestCase):
    def test_token_ids_round_trip(self):
        long_ids = list(range(1000))
        self.assertEqual(prp.pack_token_ids(long_ids)[0], "array")
        self.assertEqual(prp.unpack_token_ids(prp.pack_token_ids(long_ids)), long_ids)
        short = [1, 2, 3]
        self.assertEqual(prp.pack_token_ids(short), ("raw", short))
        batch = [list(range(500)), [7]]
        self.assertEqual(prp.unpack_token_ids(prp.pack_token_ids(batch)), batch)
        mixed = ["a"] * 1000
        self.assertEqual(prp.pack_token_ids(mixed), ("raw", mixed))
        self.assertEqual(prp.unpack_token_ids(prp.pack_token_ids(None)), None)

    def test_snapshot_headers(self):
        self.assertIsNone(prp.snapshot_headers(None))
        raw = [(b"x-a", b"1"), (b"x-a", b"2"), (b"x-b", b"3")]
        request = SimpleNamespace(headers=Headers(raw=raw))
        self.assertEqual(prp.snapshot_headers(request), raw)
        mapping = SimpleNamespace(headers={"X-Smg-Routing-Key": "k"})
        self.assertEqual(prp.snapshot_headers(mapping), [(b"x-smg-routing-key", b"k")])
        self.assertEqual(prp.snapshot_headers(object()), [])

    def test_request_changes_replay(self):
        request = _chat_request(
            chat_template_kwargs={"reasoning_effort": "low", "k": 1}
        )
        expected = request.model_copy(deep=True)
        snapshot = prp._snapshot_request_state(request)

        # What conversions do: in-place dict edits, reassignments, same-value sets.
        request.chat_template_kwargs.pop("reasoning_effort")
        request.reasoning_effort = "low"
        request.skip_special_tokens = request.skip_special_tokens
        for target in (expected,):
            target.chat_template_kwargs.pop("reasoning_effort")
            target.reasoning_effort = "low"
            target.skip_special_tokens = target.skip_special_tokens

        changes = prp._collect_request_changes(request, snapshot)
        self.assertNotIn("messages", changes)
        replayed = _chat_request(
            chat_template_kwargs={"reasoning_effort": "low", "k": 1}
        )
        for name, value in changes.items():
            setattr(replayed, name, value)
        self.assertEqual(replayed.model_dump(), expected.model_dump())
        self.assertEqual(replayed.model_fields_set, expected.model_fields_set)

    def test_rebound_messages_are_reported(self):
        request = _chat_request()
        snapshot = prp._snapshot_request_state(request)
        request.messages = list(request.messages)
        self.assertIn("messages", prp._collect_request_changes(request, snapshot))

    def test_exceptions_cross_the_boundary_with_their_type(self):
        http = prp._local_exception(
            prp._portable_exception(HTTPException(status_code=400, detail="bad"))
        )
        self.assertIsInstance(http, HTTPException)
        self.assertEqual((http.status_code, http.detail), (400, "bad"))

        value_error = ValueError("invalid")
        self.assertIs(prp._portable_exception(value_error), value_error)

        class Unpicklable(ValueError):
            def __init__(self, a, b):
                super().__init__(f"{a}-{b}")

        carried = prp._local_exception(prp._portable_exception(Unpicklable(1, 2)))
        self.assertIs(type(carried), ValueError)
        self.assertEqual(str(carried), "1-2")

        class Opaque(Exception):
            def __init__(self, a, b):
                super().__init__(f"{a}-{b}")

        carried = prp._local_exception(prp._portable_exception(Opaque(1, 2)))
        self.assertIsInstance(carried, RuntimeError)
        self.assertIn("1-2", str(carried))

    def test_child_convert_reports_fallback_and_errors(self):
        class Handler:
            def __init__(self, behaviour):
                self.behaviour = behaviour

            def _convert_to_internal_request(self, request, raw_request):
                if self.behaviour == "client":
                    return raw_request.client
                if self.behaviour == "error":
                    raise ValueError("nope")
                adapted = SimpleNamespace(input_ids=list(range(600)))
                request.reasoning_effort = "high"
                return adapted, request

        handlers = {}
        state = SimpleNamespace(handler=lambda cls: handlers[cls])
        with mock.patch.object(prp, "_CHILD_STATE", state):
            for behaviour in ("client", "error", "ok"):
                cls = type(f"H_{behaviour}", (Handler,), {})
                handlers[cls] = Handler(behaviour)
                result = prp._child_convert(cls, _chat_request(), [(b"a", b"b")])
                if behaviour == "client":
                    self.assertEqual(result[0], "fallback")
                elif behaviour == "error":
                    self.assertEqual(result[0], "error")
                    self.assertIsInstance(result[1], ValueError)
                else:
                    status, adapted, packed, (kind, changes) = result
                    self.assertEqual(status, "ok")
                    self.assertIsNone(adapted.input_ids)
                    self.assertEqual(prp.unpack_token_ids(packed), list(range(600)))
                    self.assertEqual(
                        (kind, changes), ("changes", {"reasoning_effort": "high"})
                    )

    def test_convert_before_ready_warns_once_and_declines(self):
        class Opted:
            pass

        class NotOpted:
            pass

        pre = prp.ProcessRequestPreprocessor.__new__(prp.ProcessRequestPreprocessor)
        pre._pool = object()  # started, warmup not finished
        pre._ready = False
        pre._disabled_reason = None
        pre._handler_classes = (Opted,)
        pre._warned = set()

        async def convert_all():
            return [
                await pre.convert(handler, _chat_request(), None)
                for handler in (Opted(), Opted(), NotOpted())
            ]

        with self.assertLogs(prp.logger, level="WARNING") as logs:
            self.assertEqual(asyncio.run(convert_all()), [None, None, None])
        self.assertEqual(len(logs.output), 1)
        self.assertIn("not ready yet", logs.output[0])

    def test_warn_if_slow_preprocessing_logs_responses_request_id(self):
        request = ResponsesRequest(
            model="tiny", input="hello", request_id="resp_slow_123"
        )
        with envs.SGLANG_LOG_SLOW_PREPROCESSING_MS.override(10):
            with self.assertLogs(
                "sglang.srt.entrypoints.openai.serving_base", level="WARNING"
            ) as logs:
                warn_if_slow_preprocessing(
                    what="responses conversion on the in-process thread",
                    elapsed_s=0.05,
                    request=request,
                )
        self.assertEqual(len(logs.output), 1)
        self.assertIn("rid=resp_slow_123", logs.output[0])

    def test_child_process_messages_reports_ok_fallback_and_errors(self):
        def _result(prompt_ids, **extra):
            return MessageProcessingResult(
                prompt="",
                prompt_ids=prompt_ids,
                image_data=None,
                audio_data=None,
                video_data=None,
                modalities=[],
                stop=[],
                **extra,
            )

        def _call(fn):
            handler = SimpleNamespace(_process_messages=fn)
            state = SimpleNamespace(handler=lambda cls: handler)
            with mock.patch.object(prp, "_CHILD_STATE", state):
                return prp._child_process_messages(
                    handler_cls=object,
                    chat_request=_chat_request(),
                    is_multimodal=False,
                    output_constrained=False,
                )

        def ok_fn(request, is_multimodal, *, output_constrained=False):
            request.chat_template_kwargs = {"merged": True}
            return _result(list(range(300)))

        status, processed, packed, ctk = _call(ok_fn)
        self.assertEqual(status, "ok")
        self.assertEqual(processed.prompt_ids, [])
        self.assertEqual(packed[0], "array")
        self.assertEqual(prp.unpack_token_ids(packed), list(range(300)))
        self.assertEqual(ctk, {"merged": True})

        # ResponseTemplateToolDetector attaches a local closure that must fall
        # back instead of failing pickle.
        status, reason = _call(
            lambda request, is_multimodal, *, output_constrained=False: _result(
                [1, 2, 3], message_start_tool_call_constraint=lambda: None
            )
        )
        self.assertEqual(status, "fallback")
        self.assertIn("message_start_tool_call_constraint", reason)

        for exc_cls, msg, cause in (
            (ValueError, "bad template", None),
            (ValueError, "bad tool json", ValueError("invalid json at col 6")),
            (KimiK3ToolSchemaInternalError, "walle internal", None),
        ):

            def err_fn(
                request,
                is_multimodal,
                *,
                output_constrained=False,
                _cls=exc_cls,
                _msg=msg,
                _cause=cause,
            ):
                if _cause is not None:
                    raise _cls(_msg) from _cause
                raise _cls(_msg)

            status, exc, remote_tb, original_cause = _call(err_fn)
            self.assertEqual(status, "error")
            rehydrated = prp._local_exception(exc)
            self.assertIs(type(rehydrated), exc_cls)
            self.assertEqual(str(rehydrated), msg)
            self.assertIn(exc_cls.__name__, remote_tb)
            self.assertEqual(original_cause, str(cause) if cause is not None else None)


# ----------------------------------------------------------------------------
# End to end with spawned children and a tiny local model
# ----------------------------------------------------------------------------


def _make_tiny_model(path: str) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = ["hello world, a tiny tokenizer for tests; def f(x): return x"] * 50
    tokenizer.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="</s>",
    )
    fast.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}"
        "<|im_end|>\n{% endfor %}{% if tools %}<|im_start|>tools\n{{ tools | tojson }}"
        "<|im_end|>\n{% endif %}{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% endif %}"
    )
    fast.save_pretrained(path)
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 2,
        "vocab_size": 600,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-5,
        "torch_dtype": "bfloat16",
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)


def _wait(predicate, timeout=_READY_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


async def _max_loop_lag(coro_fn):
    lags = []
    done = asyncio.Event()

    async def ticker():
        while not done.is_set():
            t = time.perf_counter()
            await asyncio.sleep(0.001)
            lags.append(time.perf_counter() - t - 0.001)

    task = asyncio.create_task(ticker())
    await asyncio.sleep(0.05)
    lags.clear()
    await coro_fn()
    done.set()
    await task
    return max(lags)


class TestProcessRequestPreprocessorEndToEnd(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.parser.template_manager import TemplateManager
        from sglang.srt.runtime_context import get_model, get_serving, publish
        from sglang.srt.server_args import ServerArgs

        cls.model_dir = tempfile.mkdtemp(prefix="sglang-tiny-")
        _make_tiny_model(cls.model_dir)
        cls.env = mock.patch.dict(
            os.environ,
            {
                "SGLANG_REQUEST_PREPROCESSOR_MODE": "process",
                "SGLANG_REQUEST_PREPROCESSOR_PROCESSES": "1",
            },
        )
        cls.env.start()
        server_args = ServerArgs(
            model_path=cls.model_dir, device="cpu", skip_server_warmup=True
        )
        publish(server_args, role="tokenizer")
        cls.tokenizer_manager = TokenizerManager.create_for_request_preprocessing(
            server_args
        )
        cls.tokenizer_manager.init_request_preprocessor()
        cls.template_manager = TemplateManager()
        cls.template_manager.initialize_templates(
            tokenizer_manager=cls.tokenizer_manager,
            model_path=get_model().model_path,
            chat_template=get_serving().chat_template,
            completion_template=get_serving().completion_template,
        )
        cls.handler_classes = (
            OpenAIServingChat,
            ClientReadingServingChat,
            GilHeavyServingChat,
            K3ToolServingChat,
            CtkMutatingServingChat,
            ErrorRaisingServingChat,
            MultimodalOpenAIServingChat,
        )
        cls.tokenizer_manager.maybe_start_process_request_preprocessor(
            cls.template_manager, handler_classes=cls.handler_classes
        )
        cls.preprocessor = cls.tokenizer_manager.process_request_preprocessor
        assert _wait(lambda: cls.preprocessor.ready), cls.preprocessor._disabled_reason

    @classmethod
    def tearDownClass(cls):
        cls.preprocessor.shutdown()
        cls.tokenizer_manager._request_preprocessor_executor.shutdown(wait=True)
        cls.env.stop()
        shutil.rmtree(cls.model_dir, ignore_errors=True)

    def _handler(self, cls=OpenAIServingChat):
        return cls(self.tokenizer_manager, self.template_manager)

    def test_process_slow_log(self):
        chat = self._handler()
        responses = self._handler(OpenAIServingResponses)

        async def run():
            for api in ("chat", "responses"):
                rid = f"{api}_slow_123"
                for threshold in (200, 0, -1, 10**9):
                    with (
                        self.subTest(api=api, threshold=threshold),
                        self._forbid_thread_fallback(),
                        envs.SGLANG_LOG_SLOW_PREPROCESSING_MS.override(threshold),
                        mock.patch.object(prp, "time", wraps=time) as clock,
                        mock.patch.object(prp.logger, "warning") as warning,
                    ):
                        # Backdate submission only; keep the real spawn/IPC path.
                        times = (time.monotonic_ns() - d for d in (10**9, 0))
                        clock.monotonic_ns.side_effect = times
                        if api == "chat":
                            await chat._run_request_conversion(
                                _chat_request(rid=rid),
                                _RawRequest({}),
                            )
                        else:
                            await self._make_responses_request(
                                responses,
                                self._responses_request(request_id=rid),
                            )
                        if threshold != 200:
                            warning.assert_not_called()
                            continue
                        warning.assert_called_once()
                        fmt, *args = warning.call_args.args
                        message = fmt % tuple(args)
                        self.assertTrue(message.startswith("Slow request conversion"))
                        self.assertRegex(message, r"total_ms=[0-9.]+ ms, api=")
                        self.assertIn(f"api={api}", message)
                        self.assertIn(f"rid={rid}", message)
                        total, queue, execution, returned = [
                            float(re.search(rf"{key}_ms=([0-9.]+)", message)[1])
                            for key in ("total", "queue", "execution", "return")
                        ]
                        self.assertGreaterEqual(queue, 1000)
                        self.assertAlmostEqual(
                            total,
                            queue + execution + returned,
                            delta=0.01,
                        )

        asyncio.run(run())

    def test_matches_in_process_conversion(self):
        handler = self._handler()
        raw_request = _RawRequest(
            {"x-smg-routing-key": "rk", "x-data-parallel-rank": "2"}
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": f"tool_{i}",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                    },
                },
            }
            for i in range(3)
        ]
        variants = [
            {},
            {"tools": tools, "tool_choice": "auto"},
            {"chat_template_kwargs": {"reasoning_effort": "low", "foo": 1}},
            {"n_msgs": 300, "content": "long " * 50},
        ]

        async def run():
            for kwargs in variants:
                in_process = _chat_request(**kwargs)
                out_of_process = in_process.model_copy(deep=True)
                expected, expected_request = handler._convert_to_internal_request(
                    in_process, raw_request
                )
                adapted, processed = await handler._run_request_conversion(
                    out_of_process, raw_request
                )
                self.assertIs(processed, out_of_process)
                self.assertEqual(adapted.__dict__, expected.__dict__, kwargs)
                self.assertEqual(processed.model_dump(), expected_request.model_dump())
                self.assertEqual(
                    processed.model_fields_set, expected_request.model_fields_set
                )

        asyncio.run(run())

    def test_conversion_errors_keep_their_type(self):
        handler = self._handler()

        async def run():
            with (
                mock.patch.object(prp, "time") as clock,
                self.assertNoLogs(prp.logger, level="WARNING"),
                self.assertRaises(HTTPException) as ctx,
            ):
                clock.monotonic_ns.side_effect = (0, time.monotonic_ns() + 10**9)
                await handler._run_request_conversion(
                    _chat_request(), _RawRequest({"x-data-parallel-rank": "abc"})
                )
            self.assertEqual(ctx.exception.status_code, 400)

        asyncio.run(run())

    def test_child_grammar_uses_canonical_tool_parameters(self):
        """Walle drops const. The grammar built in a child must allow the repaired value."""
        from xgrammar import Grammar
        from xgrammar.testing import _is_grammar_accept_string

        raw = {"type": "integer", "const": 7}
        parameters = {"type": "object", "properties": {"n": raw}, "required": ["n"]}
        request = _chat_request(
            tools=[
                {
                    "type": "function",
                    "function": {"name": "f", "strict": True, "parameters": parameters},
                }
            ],
            tool_choice="required",
        )
        request._kimi_k3_canonical_parameters = [
            {**parameters, "properties": {"n": {"type": "integer"}}}
        ]
        adapted, _ = asyncio.run(
            self.preprocessor.convert(self._handler(K3ToolServingChat), request, None)
        )
        grammar = Grammar.from_structural_tag(adapted.sampling_params["structural_tag"])
        begin = '<|open|>tools<|sep|><|open|>call tool="f" index="1"<|sep|>'
        end = "<|close|>call<|sep|><|close|>tools<|sep|>"
        argument = (
            '<|open|>argument key="n" type="number"<|sep|>8<|close|>argument<|sep|>'
        )
        self.assertTrue(_is_grammar_accept_string(grammar, begin + argument + end))
        self.assertFalse(_is_grammar_accept_string(grammar, begin + end))

    def test_non_header_access_falls_back_to_thread(self):
        handler = self._handler(ClientReadingServingChat)
        raw_request = _RawRequest({})

        async def run():
            with (
                mock.patch.object(prp, "time") as clock,
                self.assertLogs(prp.logger, level="WARNING") as logs,
            ):
                clock.monotonic_ns.side_effect = (0, time.monotonic_ns() + 10**9)
                adapted, _ = await handler._run_request_conversion(
                    _chat_request(), raw_request
                )
            self.assertEqual(len(logs.output), 1)
            self.assertIn("raw_request.client", logs.output[0])
            return adapted

        adapted = asyncio.run(run())
        self.assertGreater(len(adapted.input_ids), 0)

    def test_event_loop_stays_responsive(self):
        handler = self._handler(GilHeavyServingChat)
        _gil_text()  # build the input outside the timed region
        started = time.perf_counter()
        _hold_gil()
        gil_hold_s = time.perf_counter() - started

        async def run():
            request = _chat_request()
            in_thread = await _max_loop_lag(
                lambda: self.tokenizer_manager.run_in_request_preprocessor(
                    handler._convert_to_internal_request, request, _RawRequest({})
                )
            )
            in_process = await _max_loop_lag(
                lambda: handler._run_request_conversion(
                    _chat_request(), _RawRequest({})
                )
            )
            return in_thread, in_process

        in_thread, in_process = asyncio.run(run())
        # Sanity check of the setup: on the thread the GIL-holding call stalls
        # the loop for about its whole duration.
        self.assertGreater(in_thread, gil_hold_s / 2, (in_thread, gil_hold_s))
        self.assertLess(in_process, gil_hold_s / 2, (in_process, gil_hold_s))

    def test_broken_pool_restarts(self):
        handler = self._handler()
        pool = self.preprocessor._pool
        for pid in list(pool._processes):
            os.kill(pid, signal.SIGKILL)

        async def convert():
            return await handler._run_request_conversion(_chat_request(), None)

        adapted, _ = asyncio.run(convert())  # served by the thread fallback
        self.assertGreater(len(adapted.input_ids), 0)
        self.assertTrue(_wait(lambda: self.preprocessor._pool is not pool))
        self.assertTrue(_wait(lambda: self.preprocessor.ready))
        adapted, _ = asyncio.run(convert())
        self.assertGreater(len(adapted.input_ids), 0)

    def _responses_request(self, **kwargs) -> ResponsesRequest:
        kwargs.setdefault("model", self.tokenizer_manager.served_model_name)
        kwargs.setdefault("input", "hello world")
        return ResponsesRequest(**kwargs)

    def _make_responses_request(self, handler, request):
        return handler._make_request(
            request=request,
            prev_response=None,
            tokenizer=self.tokenizer_manager.tokenizer,
        )

    def _swap_chat_handler_cls(self, chat_cls):
        return mock.patch.object(self.preprocessor, "_chat_handler_cls", chat_cls)

    @contextmanager
    def _forbid_thread_fallback(self):
        async def fail_fallback(*_args, **_kwargs):
            raise AssertionError("unexpected fallback to in-process thread")

        with mock.patch.object(
            self.tokenizer_manager,
            "run_in_request_preprocessor",
            side_effect=fail_fallback,
        ):
            yield

    @contextmanager
    def _thread_mode_only(self):
        with mock.patch.object(
            self.tokenizer_manager, "process_request_preprocessor", None
        ):
            yield

    @contextmanager
    def _inline_mode_only(self):
        async def run_inline(func, *args, **kwargs):
            return func(*args, **kwargs)

        with (
            self._thread_mode_only(),
            mock.patch.object(
                self.tokenizer_manager,
                "run_in_request_preprocessor",
                side_effect=run_inline,
            ),
        ):
            yield

    def test_responses_preprocessing_counts_toward_ttft_and_gt_arrival(self):
        """Queued conversion used to shift both timing origins to generation."""
        from sglang.srt.cache_accounting import gt
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.entrypoints.openai import serving_responses
        from sglang.srt.observability import req_time_stats
        from sglang.srt.sampling.sampling_params import SamplingParams

        manager = self.tokenizer_manager
        handler = self._handler(OpenAIServingResponses)
        convert = handler._run_process_messages

        async def run(stream):
            clock = mock.Mock(return_value=100.0)
            observed = []

            async def queued_conversion(**kwargs):
                # Advance the handler clock only when conversion leaves the queue.
                ready = asyncio.Event()
                asyncio.get_running_loop().call_soon(ready.set)
                await ready.wait()
                clock.return_value = 107.0
                return await convert(**kwargs)

            async def generate(obj, request):
                obj.normalize_batch_and_arguments()
                with (
                    mock.patch.object(req_time_stats, "time", perf_counter=clock),
                    mock.patch.object(gt, "_clock", clock),
                ):
                    manager._init_req_state(obj, request)
                    manager._track_cache_gt(obj)
                state = manager.rid_to_state[obj.rid]
                state.time_stats.set_first_token_time(108.0)
                observed.append(
                    (
                        obj.received_time,
                        state.time_stats.get_first_token_latency(),
                        state.cache_gt.arrival,
                    )
                )
                yield {
                    "text": "ok",
                    "meta_info": {
                        "id": obj.rid,
                        "prompt_tokens": 2,
                        "completion_tokens": 1,
                        "finish_reason": {"type": "stop"},
                    },
                }

            with (
                mock.patch.object(serving_responses, "monotonic_time", clock),
                mock.patch.object(handler, "_run_process_messages", queued_conversion),
                mock.patch.multiple(
                    manager,
                    create=True,
                    generate_request=generate,
                    rid_to_state={},
                    enable_trace=False,
                    disaggregation_mode=DisaggregationMode.NULL,
                    preferred_sampling_params=None,
                    sampling_params_class=SamplingParams,
                    _cache_gt=gt.CacheGtAccountant(mock.AsyncMock(), wait_seconds=0),
                ),
            ):
                result = await handler.create_responses(
                    self._responses_request(stream=stream, store=False)
                )
                if stream:
                    events = [event async for event in result.body_iterator]
                    self.assertIn("response.completed", "".join(events))
                else:
                    self.assertEqual(result.status, "completed")
                self.assertEqual(observed, [(100.0, 8.0, 100.0)])

        for mode in (self._thread_mode_only, self._forbid_thread_fallback):
            for stream in (False, True):
                with self.subTest(mode=mode.__name__, stream=stream), mode():
                    asyncio.run(run(stream))

    def test_responses_make_request_matches_in_process(self):
        handler = self._handler(OpenAIServingResponses)
        tools = [
            {
                "type": "function",
                "name": "lookup",
                "description": "Lookup a key",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"],
                },
            }
        ]
        multi_turn = [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"},
        ]
        long_text = "long prompt token " * 250
        variants = [
            {"input": "hello world"},
            {"input": multi_turn},
            {"input": "find weather", "tools": tools, "tool_choice": "auto"},
            {"input": "find weather", "tools": tools, "tool_choice": "required"},
            {"input": "find weather", "tools": tools, "tool_choice": "none"},
            {"input": long_text},
        ]

        async def run():
            for kwargs in variants:
                req_proc = self._responses_request(**kwargs)
                req_thread = self._responses_request(**kwargs)
                req_direct = self._responses_request(**kwargs)

                with self._forbid_thread_fallback():
                    res_proc = await self._make_responses_request(handler, req_proc)
                with self._thread_mode_only():
                    res_thread = await self._make_responses_request(handler, req_thread)
                with self._inline_mode_only():
                    res_direct = await self._make_responses_request(handler, req_direct)

                self.assertEqual(res_proc[0], res_direct[0], kwargs)
                self.assertEqual(res_proc[1], res_direct[1], kwargs)
                self.assertEqual(res_proc[2], res_direct[2], kwargs)
                self.assertEqual(res_proc[3].__dict__, res_direct[3].__dict__, kwargs)
                self.assertEqual(res_thread[3].__dict__, res_direct[3].__dict__, kwargs)
                self.assertEqual(
                    req_proc.chat_template_kwargs,
                    req_direct.chat_template_kwargs,
                    kwargs,
                )
                if kwargs.get("input") is long_text:
                    self.assertGreaterEqual(len(res_proc[3].prompt_ids), 500)

            req_ctk = self._responses_request(chat_template_kwargs={"caller": 1})
            with (
                self._forbid_thread_fallback(),
                self._swap_chat_handler_cls(CtkMutatingServingChat),
            ):
                await self._make_responses_request(handler, req_ctk)
            self.assertEqual(
                req_ctk.chat_template_kwargs,
                {"caller": 1, "server_default": "from_child"},
            )

        asyncio.run(run())

    def test_responses_process_mode_k3_tools_and_canonical_schema(self):
        """Canonical K3 tool parameters resolved in parent must drive child structural tag generation."""
        from xgrammar import Grammar
        from xgrammar.testing import _is_grammar_accept_string

        handler = self._handler(OpenAIServingResponses)
        handler.tool_call_parser = "kimi_k3"
        raw_params = {
            "type": "object",
            "properties": {"n": {"type": "integer", "const": 7}},
            "required": ["n"],
        }
        canonical_params = [
            {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": ["n"],
            }
        ]
        req_proc = self._responses_request(
            input="call f",
            tools=[
                {
                    "type": "function",
                    "name": "f",
                    "strict": True,
                    "parameters": raw_params,
                }
            ],
            tool_choice="required",
        )
        req_direct = req_proc.model_copy(deep=True)

        async def fake_resolve(chat_request, raw_request=None):
            chat_request._kimi_k3_canonical_parameters = canonical_params

        async def run():
            with (
                self._forbid_thread_fallback(),
                mock.patch.object(
                    handler, "_resolve_kimi_k3_tool_schemas", side_effect=fake_resolve
                ),
                self._swap_chat_handler_cls(K3ToolServingChat),
            ):
                _, _, _, proc_msg = await self._make_responses_request(
                    handler, req_proc
                )
            with (
                mock.patch.object(
                    handler, "_resolve_kimi_k3_tool_schemas", side_effect=fake_resolve
                ),
                self._inline_mode_only(),
            ):
                _, _, _, direct_msg = await self._make_responses_request(
                    handler, req_direct
                )
            return proc_msg, direct_msg

        proc_msg, direct_msg = asyncio.run(run())
        self.assertIsNotNone(proc_msg.tool_call_constraint)
        self.assertEqual(
            proc_msg.tool_call_constraint[0], direct_msg.tool_call_constraint[0]
        )
        proc_grammar = Grammar.from_structural_tag(proc_msg.tool_call_constraint[1])
        direct_grammar = Grammar.from_structural_tag(direct_msg.tool_call_constraint[1])
        begin = '<|open|>tools<|sep|><|open|>call tool="f" index="1"<|sep|>'
        end = "<|close|>call<|sep|><|close|>tools<|sep|>"
        valid = (
            begin
            + '<|open|>argument key="n" type="number"<|sep|>8<|close|>argument<|sep|>'
            + end
        )
        invalid = begin + end
        self.assertTrue(_is_grammar_accept_string(proc_grammar, valid))
        self.assertTrue(_is_grammar_accept_string(direct_grammar, valid))
        self.assertFalse(_is_grammar_accept_string(proc_grammar, invalid))
        self.assertFalse(_is_grammar_accept_string(direct_grammar, invalid))

    def test_responses_process_mode_error_does_not_leak_remote_traceback(self):
        """Child errors in create_responses must keep original __cause__ text without leaking _RemoteTraceback."""
        handler = self._handler(OpenAIServingResponses)

        async def run(chat_template_kwargs=None):
            with (
                self._forbid_thread_fallback(),
                self._swap_chat_handler_cls(ErrorRaisingServingChat),
            ):
                return await handler.create_responses(
                    self._responses_request(chat_template_kwargs=chat_template_kwargs)
                )

        unchained = asyncio.run(run())
        self.assertEqual(unchained.status_code, 400)
        unchained_msg = json.loads(unchained.body)["error"]["message"]
        self.assertEqual(unchained_msg, "synthetic child failure None")
        self.assertNotIn("Traceback", unchained_msg)
        self.assertNotIn("_child_process_messages", unchained_msg)

        chained = asyncio.run(run({"chained_error": True}))
        self.assertEqual(chained.status_code, 400)
        chained_msg = json.loads(chained.body)["error"]["message"]
        self.assertEqual(chained_msg, "outer child failure inner detail")
        self.assertNotIn("Traceback", chained_msg)
        self.assertNotIn("_child_process_messages", chained_msg)

    def test_responses_process_mode_event_loop_stays_responsive(self):
        handler = self._handler(OpenAIServingResponses)
        orig_process_messages = handler._process_messages

        def gil_heavy_process_messages(*args, **kwargs):
            _hold_gil()
            return orig_process_messages(*args, **kwargs)

        _gil_text()
        started = time.perf_counter()
        _hold_gil()
        gil_hold_s = time.perf_counter() - started

        async def run():
            with (
                self._thread_mode_only(),
                mock.patch.object(
                    handler, "_process_messages", side_effect=gil_heavy_process_messages
                ),
            ):
                in_thread = await _max_loop_lag(
                    lambda: self._make_responses_request(
                        handler, self._responses_request()
                    )
                )
            with (
                self._forbid_thread_fallback(),
                self._swap_chat_handler_cls(GilHeavyServingChat),
            ):
                in_process = await _max_loop_lag(
                    lambda: self._make_responses_request(
                        handler, self._responses_request()
                    )
                )
            return in_thread, in_process

        in_thread, in_process = asyncio.run(run())
        self.assertGreater(in_thread, gil_hold_s / 2, (in_thread, gil_hold_s))
        self.assertLess(in_process, gil_hold_s / 2, (in_process, gil_hold_s))

    def test_responses_broken_pool_falls_back_to_thread(self):
        """A broken preprocessor pool killed before submission must fall back to the thread and restart."""
        handler = self._handler(OpenAIServingResponses)
        pool = self.preprocessor._pool
        for pid in list(pool._processes):
            os.kill(pid, signal.SIGKILL)

        async def make():
            return await self._make_responses_request(
                handler, self._responses_request()
            )

        _, _, _, fallback_msg = asyncio.run(make())
        self.assertGreater(len(fallback_msg.prompt_ids), 0)
        self.assertTrue(_wait(lambda: self.preprocessor._pool is not pool))
        self.assertTrue(_wait(lambda: self.preprocessor.ready))
        with self._forbid_thread_fallback():
            _, _, _, recovered_msg = asyncio.run(make())
        self.assertEqual(recovered_msg.prompt_ids, fallback_msg.prompt_ids)

    def test_responses_multimodal_refs_survive_process_mode(self):
        handler = self._handler(OpenAIServingResponses)
        image_url = "https://example.com/test.png"
        mm_input = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "describe this"},
                    {"type": "input_image", "image_url": image_url, "detail": "high"},
                ],
            }
        ]

        openai_template_manager = MultimodalOpenAIServingChat(
            tokenizer_manager=self.tokenizer_manager,
            template_manager=self.template_manager,
        ).template_manager

        async def run():
            with (
                mock.patch.object(
                    self.tokenizer_manager.model_config, "is_multimodal", True
                ),
                mock.patch.object(handler, "template_manager", openai_template_manager),
            ):
                with (
                    self._forbid_thread_fallback(),
                    self._swap_chat_handler_cls(MultimodalOpenAIServingChat),
                ):
                    _, _, _, proc_msg = await self._make_responses_request(
                        handler, self._responses_request(input=mm_input)
                    )
                with self._inline_mode_only():
                    _, _, _, direct_msg = await self._make_responses_request(
                        handler, self._responses_request(input=mm_input)
                    )
            return proc_msg, direct_msg

        proc_msg, direct_msg = asyncio.run(run())
        self.assertIsNotNone(proc_msg.image_data)
        self.assertEqual(proc_msg.image_data, direct_msg.image_data)
        self.assertEqual(proc_msg.prompt_ids, direct_msg.prompt_ids)
        self.assertEqual(proc_msg.prompt, direct_msg.prompt)


class TestProcessRequestPreprocessorDisables(TestProcessRequestPreprocessorEndToEnd):
    """Startup failures disable the preprocessor instead of failing requests."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()

    def _start(self, tokenizer_manager, template_manager):
        return prp.ProcessRequestPreprocessor(
            tokenizer_manager=tokenizer_manager,
            template_manager=template_manager,
            handler_classes=(OpenAIServingChat,),
            num_processes=1,
        )

    def test_responses_restart_failure_falls_back_once_per_request(self):
        manager = self.tokenizer_manager
        handler = self._handler(OpenAIServingResponses)
        preprocessor = self._start(manager, self.template_manager)
        self.addCleanup(preprocessor.shutdown)
        self.assertTrue(_wait(lambda: preprocessor.ready))
        for pid in list(preprocessor._pool._processes):
            os.kill(pid, signal.SIGKILL)

        with (
            mock.patch.object(manager, "process_request_preprocessor", preprocessor),
            mock.patch.object(
                prp,
                "ProcessPoolExecutor",
                side_effect=OSError(errno.EMFILE, "Too many open files"),
            ) as restart,
            mock.patch.object(
                manager,
                "run_in_request_preprocessor",
                wraps=manager.run_in_request_preprocessor,
            ) as thread,
        ):
            for _ in range(2):
                _, _, _, msg = asyncio.run(
                    self._make_responses_request(handler, self._responses_request())
                )
                self.assertTrue(msg.prompt_ids)
                thread.assert_awaited_once()
                thread.reset_mock()
            restart.assert_called_once()
            self.assertFalse(preprocessor.ready)
            self.assertIsNone(preprocessor._pool)

    def test_fingerprint_mismatch_disables(self):
        template_manager = SimpleNamespace(
            chat_template_name="something-else",
            completion_template_name=None,
            jinja_template_content_format=None,
        )
        preprocessor = self._start(self.tokenizer_manager, template_manager)
        try:
            self.assertTrue(_wait(lambda: preprocessor._disabled_reason is not None))
            self.assertIn("chat_template_name", preprocessor._disabled_reason)
            self.assertFalse(preprocessor.accepts(self._handler()))
        finally:
            preprocessor.shutdown()

    def test_child_init_failure_disables(self):
        manager = FailingTokenizerManager.__new__(FailingTokenizerManager)
        manager.server_args = self.tokenizer_manager.server_args
        manager.tokenizer = self.tokenizer_manager.tokenizer
        preprocessor = self._start(manager, self.template_manager)
        try:
            self.assertTrue(_wait(lambda: preprocessor._disabled_reason is not None))
            self.assertIn("failed to start", preprocessor._disabled_reason)
        finally:
            preprocessor.shutdown()

    # The inherited end-to-end tests already ran on the parent class.
    test_matches_in_process_conversion = None
    test_conversion_errors_keep_their_type = None
    test_non_header_access_falls_back_to_thread = None
    test_child_grammar_uses_canonical_tool_parameters = None
    test_event_loop_stays_responsive = None
    test_broken_pool_restarts = None
    test_responses_preprocessing_counts_toward_ttft_and_gt_arrival = None
    test_responses_make_request_matches_in_process = None
    test_responses_process_mode_k3_tools_and_canonical_schema = None
    test_responses_process_mode_error_does_not_leak_remote_traceback = None
    test_responses_process_mode_event_loop_stays_responsive = None
    test_responses_broken_pool_falls_back_to_thread = None
    test_responses_multimodal_refs_survive_process_mode = None


if __name__ == "__main__":
    unittest.main()
