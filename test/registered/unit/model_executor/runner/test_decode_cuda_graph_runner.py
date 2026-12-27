"""Unit tests for ``DecodeCudaGraphRunner`` capture-phase profiling — CPU-only.

Two capture-trace modes plus their precedence:

  * **Original single-trace** (``SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE``):
    ``create_cuda_capture_profile`` builds an *unscheduled* profiler
    (``record_shapes`` only, no schedule / no ``on_trace_ready``); the combined
    trace is exported in ``finish_cuda_capture_profile`` via
    ``export_cuda_graph_capture_trace``.
  * **Per-batch-size traces** (``SGLANG_GRAPH_BATCH_CAPTURE``): a *scheduled*
    profiler (``wait=2, warmup=0, active=1, repeat=0``) with the trace-export
    knobs (record_shapes / with_stack / with_flops / profile_memory) and an
    ``on_trace_ready`` hook that writes one trace per captured shape to
    ``<SGLANG_TORCH_PROFILER_DIR>/graph_capture_profile/`` named
    ``{runner_name}_{tag}_rank{rank}.json.gz``, where ``tag`` comes from
    ``_set_profile_trace_tag`` (bs plus whichever variants are active).
  * **Precedence**: when both env vars are set, the original single-trace path
    wins (no per-bs schedule / dir / bookkeeping).

The directory, trace naming and schedule logic runs on CPU with real graph
input buffers. The profiler and CUDA capture APIs are stubbed.
"""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor import input_buffers
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as mod
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner_backend import capture_profile as profile_mod
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_CAPTURE_TRACE = "SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE"
_BATCH_CAPTURE = "SGLANG_GRAPH_BATCH_CAPTURE"


def _make_runner(
    capture_bs=(1, 2), *, width=1, ragged=False, reserve=False, is_draft_worker=False
):
    """Build real CPU graph buffers and bucket tables, stopping before CUDA capture."""
    config = CudaGraphConfig(
        decode=PhaseConfig(backend=Backend.FULL, bs=list(capture_bs))
    )
    hf_config = SimpleNamespace(model_type="llama", architectures=["LlamaForCausalLM"])
    with (
        get_context().override_server_args(
            cuda_graph_config=config, speculative_num_draft_tokens=width
        ) as server_args,
        get_parallel().override(tp_group=SimpleNamespace(world_size=1), tp_rank=0),
        mod.envs.SGLANG_RAGGED_VERIFY_MODE.override("compact" if ragged else "static"),
        mod.envs.SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE.override(False),
        mock.patch.object(input_buffers, "_forward_input_buffer_pool", {}),
        mock.patch.object(DecodeCudaGraphRunner, "capture", lambda self: None),
    ):
        model_runner = SimpleNamespace(
            device="cpu",
            gpu_id=0,
            model=torch.nn.Module(),
            model_config=SimpleNamespace(
                is_encoder_decoder=False,
                hidden_size=8,
                vocab_size=16,
                dtype=torch.float32,
                hf_text_config=hf_config,
                hf_config=hf_config,
            ),
            server_args=server_args,
            is_draft_worker=is_draft_worker,
            lora_manager=None,
            uocr_greedy_graph=None,
            ngram_embedding_manager=SimpleNamespace(enabled=False),
            spec_algorithm=SpeculativeAlgorithm.DSPARK
            if ragged
            else SpeculativeAlgorithm.NONE,
            decode_num_tokens_per_req=lambda num_draft_tokens: num_draft_tokens,
            req_to_token_pool=SimpleNamespace(size=max(capture_bs)),
            attn_backend=SimpleNamespace(
                dllm_attention=None,
                ragged_verify_needs_padding_slot=reserve,
                init_cuda_graph_state=lambda bs, tokens: None,
                get_cuda_graph_seq_len_fill_value=lambda: 1,
                get_decode_graph_variants=lambda mode, width: None,
                glue_draft_metadata=lambda: "CPU",
            ),
            graph_shared_output=SimpleNamespace(
                get_logits_buffer=lambda vocab, rows: torch.empty((rows, vocab))
            ),
            get_pp_proxy_topk_size=lambda: 0,
            get_pp_proxy_residual_num_blocks=lambda: 0,
            get_pp_proxy_dspark_hidden_size=lambda: 0,
            get_aux_hidden_states_width=lambda: 0,
            attn_tp_sequence_sharded=lambda: False,
        )
        return DecodeCudaGraphRunner(model_runner)


class TestRaggedGraphShape(CustomTestCase):
    def test_shared_request_max_selects_same_captured_pair(self):
        runner = _make_runner([40, 64, 256], width=6, ragged=True)
        keys = {
            runner._make_graph_key(runner._capture_graph_size(bs=b, num_tokens=g))
            for b, g in runner._capture_sizes()
        }
        # Two busy ranks, plus the synthetic layout used by their idle peer.
        for local_bs in (24, 57, 60):
            layout = SimpleNamespace(bs=local_bs, graph_max_bs=60, graph_num_tokens=240)
            pair = runner._ragged_replay_shape(layout)
            self.assertEqual(pair, (64, 240))
            self.assertIn(runner._make_graph_key(pair), keys)

        for bs, expected in ((40, 40), (65, 128), (240, 240)):
            layout = SimpleNamespace(bs=bs, graph_max_bs=None, graph_num_tokens=240)
            pair = runner._ragged_replay_shape(layout)
            self.assertEqual(pair, (expected, 240))
            key = runner._make_graph_key(pair)
            self.assertIn(key, keys)
            self.assertNotEqual(key, runner._make_graph_key((64, 240)))

        # A missing slot or token bucket must reject replay.
        for bs, tokens in ((241, 240), (57, 241)):
            layout = SimpleNamespace(bs=bs, graph_max_bs=bs, graph_num_tokens=tokens)
            self.assertIsNone(runner._ragged_replay_shape(layout))
        self.assertNotIn(runner._make_graph_key(240), keys)
        runner.reserve_ragged_padding_slot = True
        for local_bs in (57, 64):
            layout = SimpleNamespace(bs=local_bs, graph_max_bs=64, graph_num_tokens=240)
            self.assertEqual(runner._ragged_replay_shape(layout), (128, 240))
        runner.ragged_verify_mode = False
        self.assertEqual(runner._capture_graph_size(bs=64, num_tokens=384), 64)

    def test_full_coverage_at_capacity_keeps_uniform_and_anchor_only_graphs(self):
        runner = _make_runner([10, 40, 60], width=6, ragged=True, reserve=True)
        for bs in (57, 60):
            layout = SimpleNamespace(
                bs=bs, graph_max_bs=60, graph_num_tokens=360, total_verify_tokens=6 * bs
            )
            self.assertEqual(runner._ragged_replay_shape(layout), (60, 360))
            layout.total_verify_tokens -= 1
            self.assertIsNone(runner._ragged_replay_shape(layout))
            layout.graph_num_tokens = 240
            self.assertIsNone(runner._ragged_replay_shape(layout))
            layout.graph_num_tokens = 60
            layout.total_verify_tokens = bs
            self.assertEqual(runner._ragged_replay_shape(layout), (60, 60))

    def test_stage_updates_offsets_in_selected_graph_only(self):
        runner = _make_runner([40, 64], width=6, ragged=True)
        key40 = (40, 240)
        key64 = (64, 240)

        def layout(lens):
            return RaggedVerifyLayout.from_verify_lens(
                verify_lens_cpu=lens, device=torch.device("cpu"), grid=[240]
            )

        small = layout([6] * 40)
        large = layout([4] * 48 + [3] * 16)
        runner._captured_ragged_layouts = {key40: small, key64: large}
        live = layout([1, 3] * 32)
        runner._stage_ragged_verify_layout(live, key64)
        self.assertTrue(torch.equal(large.verify_lens, live.verify_lens))
        self.assertTrue(torch.equal(large.qo_indptr_device, live.qo_indptr_device))
        self.assertTrue(torch.equal(large.extend_start_loc, live.extend_start_loc))
        self.assertEqual(small.verify_lens.tolist(), [6] * 40)


class TestOnTraceReadyNaming(CustomTestCase):
    @staticmethod
    def _build_on_trace_ready(*, capture_bs, rank, tmp, is_draft_worker=False):
        runner = _make_runner(capture_bs, is_draft_worker=is_draft_worker)
        runner._profiler = object()
        with (
            mock.patch.dict(
                os.environ,
                {"SGLANG_TORCH_PROFILER_DIR": tmp, _BATCH_CAPTURE: "1"},
                clear=False,
            ),
            mock.patch.object(
                profile_mod, "get_parallel", return_value=SimpleNamespace(tp_rank=rank)
            ),
            mock.patch.object(profile_mod, "profile") as mock_profile,
            mock.patch("torch.profiler.schedule"),
            mock.patch("torch.cuda.memory._record_memory_history"),
        ):
            os.environ.pop(_CAPTURE_TRACE, None)
            profile_mod.create_cuda_capture_profile(runner._capture_profile_options())
        on_trace_ready = mock_profile.call_args.kwargs["on_trace_ready"]
        return runner, on_trace_ready

    @staticmethod
    def _flush(on_trace_ready, exported):
        prof = mock.Mock()
        prof.export_chrome_trace.side_effect = exported.append
        on_trace_ready(prof)

    def test_dual_attention_variants_name_both_traces(self):
        """DSA models capture dense + sparse per bs, so two flushes per bs."""
        with tempfile.TemporaryDirectory() as tmp:
            runner, on_trace_ready = self._build_on_trace_ready(
                capture_bs=[1, 2], rank=0, tmp=tmp
            )
            trace_dir = os.path.join(tmp, "graph_capture_profile")
            runner_name = type(runner).__name__

            exported = []
            for bs in (2, 1):
                for attention_variant in ("dense", "sparse"):
                    runner._set_profile_trace_tag(bs, None, attention_variant)
                    self._flush(on_trace_ready, exported)

            self.assertEqual(
                exported,
                [
                    os.path.join(trace_dir, f"{runner_name}_bs_2_dense_rank0.json.gz"),
                    os.path.join(trace_dir, f"{runner_name}_bs_2_sparse_rank0.json.gz"),
                    os.path.join(trace_dir, f"{runner_name}_bs_1_dense_rank0.json.gz"),
                    os.path.join(trace_dir, f"{runner_name}_bs_1_sparse_rank0.json.gz"),
                ],
            )
            self.assertEqual(len(set(exported)), len(exported))


class TestProfileRunnerName(CustomTestCase):
    """DSPARK / DFLASH drafts capture with the base class at the target's
    shapes, so their traces must not share the target's runner name."""

    def test_target_and_draft_traces_do_not_collide(self):
        with tempfile.TemporaryDirectory() as tmp:
            exported = []
            for is_draft_worker in (False, True):
                runner, on_trace_ready = TestOnTraceReadyNaming._build_on_trace_ready(
                    capture_bs=[1, 2], rank=0, tmp=tmp, is_draft_worker=is_draft_worker
                )
                for bs in (2, 1):
                    runner._set_profile_trace_tag(bs, None, None)
                    TestOnTraceReadyNaming._flush(on_trace_ready, exported)
            self.assertEqual(len(exported), 4)
            self.assertEqual(len(set(exported)), len(exported))


class TestAttentionVariantSizes(CustomTestCase):
    """Variants captured only at some batch sizes, such as a megakernel's where its
    step runs, are captured and replayed by label there and once elsewhere."""

    def test_each_label_is_captured_and_replayed_only_at_its_batch_sizes(self):
        import contextlib

        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_capture_attention_variant,
        )

        variants = SimpleNamespace(
            capture_labels=("short", "long"),
            select=lambda fb: (
                "long" if fb.attention_kv_len_lower_bound >= 8 else "short"
            ),
        )
        both = [("short", "short"), ("long", "long")]
        for sizes, captures, replays in (
            # the megakernel runs bs 1 only: one graph at bs 4 and 2, both labels at 1
            (
                frozenset({1}),
                {4: [(None, None)], 2: [(None, None)], 1: both},
                {1: "long", 2: None},
            ),
            # unrestricted (the DSA and candidate variants): every label everywhere
            (None, {4: both, 2: both, 1: both}, {1: "long", 2: "long"}),
        ):
            with self.subTest(sizes=sizes):
                runner = _make_runner([1, 2, 4], width=7)
                runner.attention_graph_variants = variants
                runner.attention_variant_sizes = sizes
                captured = {}

                def capture_one_shape(bs, forward, lora, label):
                    # the label a capture runs under, and what the model reads
                    seen = (label, get_capture_attention_variant())
                    captured.setdefault(bs, []).append(seen)

                runner.capture_one_shape = capture_one_shape
                runner.backend = SimpleNamespace(
                    prepare_capture_forward=lambda *a, **k: contextlib.nullcontext()
                )
                with (
                    mock.patch.object(
                        mod,
                        "get_parallel",
                        return_value=SimpleNamespace(tp_rank=1, tp_group=None),
                    ),
                    mock.patch.object(mod, "get_available_gpu_memory", return_value=0),
                ):
                    runner._capture_one_stream()
                self.assertEqual(captured, captures)
                self.assertIsNone(get_capture_attention_variant())
                long_batch = SimpleNamespace(attention_kv_len_lower_bound=8)
                for bs, label in replays.items():
                    replayed = runner._resolve_attention_variant(long_batch, bs)
                    self.assertEqual(replayed, label, bs)


class TestRaggedVerifyLayoutPerTier(CustomTestCase):
    """Every graph variant of a token tier must replay the staged live layout."""

    def test_replay_stages_layout_of_every_variant(self):
        runner = _make_runner([1, 2, 4, 8], width=6, ragged=True)
        tier = (8, 24)
        with mock.patch.dict(
            os.environ, {"SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE": "0"}
        ):
            captured = {
                variant: runner._capture_ragged_verify_layout(tier)
                for variant in ("candidate_unfiltered", "candidate_filtered")
            }

        live = RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=torch.tensor([6, 1, 6, 3, 6], dtype=torch.int32),
            graph_num_tokens=24,
        )
        expected = live.padded_to_bucket(padded_bs=8, cap=6)
        runner._stage_ragged_verify_layout(live, tier)
        for variant, layout in captured.items():
            with self.subTest(variant=variant):
                torch.testing.assert_close(
                    layout.qo_indptr_device, expected.qo_indptr_device
                )
                torch.testing.assert_close(layout.verify_lens, expected.verify_lens)


class TestPrePlannedReplayRestage(CustomTestCase):
    """A pre-planned replay may skip copying input_ids and positions again only when
    the full load copied the same tensors, unwritten since, on the same stream."""

    def _runner(self, stream):
        runner = _make_runner([2], width=2)
        runner.bs = runner.raw_bs = 2
        runner.raw_num_token = 4
        runner.device_module = SimpleNamespace(current_stream=lambda: stream[0])
        # SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS on
        runner._restage_skip, runner._staged_inputs = True, None
        return runner

    def test_replay_copies_unless_the_full_load_staged_the_same_inputs(self):
        import torch

        changes = {
            "nothing": lambda fb, stream: None,
            "input_ids written": lambda fb, stream: fb.input_ids.add_(1),
            "input_ids replaced": lambda fb, stream: setattr(
                fb, "input_ids", fb.input_ids + 1
            ),
            "positions written": lambda fb, stream: fb.positions.add_(1),
            "positions replaced": lambda fb, stream: setattr(
                fb, "positions", fb.positions + 1
            ),
            "another stream": lambda fb, stream: stream.__setitem__(0, "plan"),
        }
        for name, change in changes.items():
            with self.subTest(change=name):
                stream = ["forward"]
                runner = self._runner(stream)
                fb = SimpleNamespace(
                    needs_forward_metadata_init=lambda: False,
                    input_ids=torch.tensor([5, 6, 7, 8]),
                    positions=torch.tensor([20, 21, 22, 23]),
                    input_embeds=None,
                )
                # what the full load_batch leaves behind
                runner._staged_inputs = runner._staged_signature(fb)
                change(fb, stream)
                for load in range(2):
                    runner.buffers.input_ids.fill_(-1)
                    runner.buffers.positions.fill_(-1)
                    runner.load_batch(fb)
                    skipped = name == "nothing" and load == 0
                    for buf, src in (
                        (runner.buffers.input_ids, fb.input_ids),
                        (runner.buffers.positions, fb.positions),
                    ):
                        want = [-1] * 4 if skipped else src.tolist()
                        self.assertEqual(buf.tolist(), want, (name, load))

    def test_inference_tensors_are_always_copied(self):
        """SGLANG_ENABLE_TORCH_INFERENCE_MODE: inference tensors keep no version, so
        a write since the full load cannot be ruled out."""
        import torch

        runner = self._runner(["forward"])
        with torch.inference_mode():
            fb = SimpleNamespace(
                needs_forward_metadata_init=lambda: False,
                input_ids=torch.tensor([5, 6, 7, 8]),
                positions=torch.tensor([20, 21, 22, 23]),
                input_embeds=None,
            )
            runner._staged_inputs = runner._staged_signature(fb)
            runner.buffers.input_ids.fill_(-1)
            runner.buffers.positions.fill_(-1)
            runner.load_batch(fb)
        self.assertEqual(runner.buffers.input_ids.tolist(), [5, 6, 7, 8])
        self.assertEqual(runner.buffers.positions.tolist(), [20, 21, 22, 23])


class TestSkipPrefilledInputs(CustomTestCase):
    """SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS: a pre-planned verify replay skips
    re-copying input_ids / positions only when they are the very tensors the plan-time
    load copied; any other source, even with equal values, is copied."""

    def _runner(self):
        r = _make_runner([8])
        r.buffers.input_ids.fill_(-1)
        r.buffers.positions.fill_(-1)
        r.raw_num_token = 3
        return r

    def _batch(self):
        return SimpleNamespace(
            input_ids=torch.arange(10, 13), positions=torch.arange(3) + 100
        )

    def _copied(self, r):
        return r.buffers.input_ids[:3].tolist(), r.buffers.positions[:3].tolist()

    def test_copies_without_a_plan_time_fill(self):
        r = self._runner()
        r._copy_replay_inputs(self._batch())
        self.assertEqual(self._copied(r), ([10, 11, 12], [100, 101, 102]))

    def test_skips_only_the_plan_time_tensors_and_only_once(self):
        r, fb = self._runner(), self._batch()
        r._prefilled_inputs = (fb.input_ids, fb.positions)
        r._copy_replay_inputs(fb)
        # Untouched: the plan-time load owns these rows.
        self.assertEqual(self._copied(r), ([-1] * 3, [-1] * 3))
        # The record is consumed: the next replay copies again.
        r._copy_replay_inputs(fb)
        self.assertEqual(self._copied(r), ([10, 11, 12], [100, 101, 102]))

    def test_equal_values_from_other_tensors_are_copied(self):
        r, other = self._runner(), self._batch()
        r._prefilled_inputs = (other.input_ids, other.positions)
        r._copy_replay_inputs(self._batch())
        self.assertEqual(self._copied(r), ([10, 11, 12], [100, 101, 102]))


class TestSubclassSeams(CustomTestCase):
    """The capture and replay steps a subclass overrides keep the stock work in the
    base runner."""

    def test_the_base_runner_keeps_no_private_or_staged_slots(self):
        r = _make_runner()
        self.assertEqual(r._private_input_slots(), frozenset())
        staged = r._take_staged_inputs(
            SimpleNamespace(), raw_bs=2, bs=4, is_ragged=False, glue_key=("k",)
        )
        self.assertEqual(staged, frozenset())

    def test_capture_metadata_and_tail_hooks(self):
        calls = []
        backend = SimpleNamespace(
            init_forward_metadata_out_graph=lambda fb, in_capture: calls.append(
                ("metadata", fb, in_capture)
            )
        )
        r = _make_runner()
        r.model_runner.capture_tail_hooks = [
            lambda *args: calls.append(("tail", *args))
        ]
        r._init_capture_attn_metadata(backend, "fb")
        r._run_capture_tail_hooks("out", "fb", 6)
        self.assertEqual(calls, [("metadata", "fb", True), ("tail", r, "out", "fb", 6)])


class TestInstalledRunnerClass(CustomTestCase):
    def test_an_installed_runner_class_wins(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        class Installed(DecodeCudaGraphRunner):
            pass

        runner = SimpleNamespace(
            decode_graph_runner_cls=None,
            spec_algorithm=SimpleNamespace(is_uno=lambda: False),
        )
        with mock.patch(
            "sglang.srt.beam_search.beam_decode_cuda_graph_runner."
            "BeamDecodeCudaGraphRunner.enabled",
            return_value=False,
        ):
            self.assertIs(
                ModelRunner._decode_cuda_graph_runner_cls(runner),
                DecodeCudaGraphRunner,
            )
        runner.decode_graph_runner_cls = Installed
        self.assertIs(ModelRunner._decode_cuda_graph_runner_cls(runner), Installed)


class TestMetadataGluePrecapture(CustomTestCase):
    def test_warmup_runs_without_the_moved_early_variant_helper(self):
        runner = _make_runner([2], width=2)
        mode = mod.ForwardMode.TARGET_VERIFY
        glue = mock.Mock(spec=mod.MetadataGlueGraph, disabled=False, NUM_WARMUP=2)
        glue.is_captured.return_value = False
        runner._metadata_glue = glue
        runner.capture_forward_mode = mode
        runner._glue_draft_inputs = mock.Mock(wraps=runner._glue_draft_inputs)
        runner.device_module = mock.Mock(spec_set=["synchronize"])
        backend = object()
        fb_view = SimpleNamespace(mamba_track_indices=None)
        with mock.patch.object(mod, "build_replay_fb_view", return_value=fb_view):
            runner._precapture_metadata_glue(
                attn_backend=backend,
                forward_batch=SimpleNamespace(forward_mode=mode),
                bs=2,
                num_tokens=4,
                attention_variant=None,
            )
        key = (2, str(mode), str(mode))
        self.assertEqual(
            glue.run.call_args_list, [mock.call(backend, fb_view, key)] * 3
        )
        runner._glue_draft_inputs.assert_called_once_with(fb_view, 4)
        self.assertEqual(runner.device_module.synchronize.call_count, 2)


if __name__ == "__main__":
    unittest.main()
