"""CPU contracts for the DCP page-layout MLA integration seams."""

import itertools
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.attention import set_mla_kv_concat_q as fused_module
from sglang.srt.environ import envs
from sglang.srt.layers.attention import cutedsl_mla_backend as cute_module
from sglang.srt.layers.attention import cutedsl_mla_splitkv as splitkv_module
from sglang.srt.layers.attention import trtllm_mla_backend as trt_module
from sglang.srt.layers.attention.cutedsl_mla_backend import CuteDslMLABackend
from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _fake_flashinfer_mla_decode(decode):
    """sys.modules entries exposing ``decode`` as FlashInfer's cute_dsl_mla_decode."""
    names = (
        "flashinfer",
        "flashinfer.cute_dsl",
        "flashinfer.cute_dsl.attention",
        "flashinfer.cute_dsl.attention.monolithic",
        "flashinfer.cute_dsl.attention.monolithic.mla_decode",
    )
    modules = {name: SimpleNamespace() for name in names}
    for parent, child in zip(names, names[1:]):
        setattr(modules[parent], child.rsplit(".", 1)[1], modules[child])
    modules[names[-1]].cute_dsl_mla_decode = decode
    return modules


def _pool_with_key(key):
    view = SimpleNamespace(key=lambda: key)
    return SimpleNamespace(layer_router=SimpleNamespace(read=lambda _layer: view))


class TestDcpPageMlaWriterContracts(CustomTestCase):
    def test_fused_fp8_wrapper_passes_page_or_token_layout_to_kernel(self):
        backend = object.__new__(TRTLLMMLABackend)
        backend.page_size = 64
        backend.runner_ids = SimpleNamespace(is_translating=False)
        backend.token_to_kv_pool = _pool_with_key(torch.zeros((4, 1, 576)))
        layer = SimpleNamespace(
            layer_id=0, tp_q_head_num=1, v_head_dim=512, head_dim=576
        )
        q = torch.zeros((1, 512), dtype=torch.bfloat16)
        q_rope = torch.zeros((1, 64), dtype=torch.bfloat16)
        k = torch.zeros((1, 1, 512), dtype=torch.bfloat16)
        k_rope = torch.zeros((1, 1, 64), dtype=torch.bfloat16)

        with (
            patch.object(
                trt_module, "set_mla_kv_concat_q_fp8_covered", return_value=True
            ) as covered,
            patch.object(
                trt_module, "set_mla_kv_concat_q_fp8", return_value=q
            ) as fused,
        ):
            for layout, expected_page_size in (("token", 0), ("page", 64)):
                backend.dcp_kv_layout = layout
                with (
                    self.subTest(layout=layout),
                    get_context().override_server_args(
                        dcp_size=3,
                        dcp_kv_layout="page" if layout == "token" else "token",
                    ),
                    get_parallel().override(dcp_rank=1, attn_dcp_rank=1),
                ):
                    query = backend._set_kv_and_concat_q_fp8_fused(
                        layer, torch.tensor([3]), q, q_rope, k, k_rope
                    )
                    self.assertIs(query, q)
                    self.assertEqual(
                        fused.call_args.kwargs["dcp_page_size"], expected_page_size
                    )
                    self.assertEqual(fused.call_args.kwargs["dcp_world_size"], 3)
                    self.assertEqual(fused.call_args.kwargs["dcp_rank"], 1)
                    self.assertEqual(covered.call_args.kwargs["dcp_world_size"], 3)
                    self.assertEqual(
                        covered.call_args.kwargs["dcp_page_size"], expected_page_size
                    )

    def test_fp8_warmup_and_launch_share_geometry_specializations(self):
        """Warmup and launch share each world/page specialization across ranks."""
        # Keep the real JIT cache and wrapper; replace only compilation/launch.
        module_cache = fused_module.cache_once(
            fused_module.set_mla_kv_concat_q_fp8_module.__wrapped__
        )
        inputs = (
            torch.empty((4, 576), dtype=torch.float8_e4m3fn),
            torch.tensor([2], dtype=torch.int64),
            torch.zeros((1, 512), dtype=torch.bfloat16),
            torch.zeros((1, 64), dtype=torch.bfloat16),
            torch.zeros((1, 1, 512), dtype=torch.bfloat16),
            torch.zeros((1, 1, 64), dtype=torch.bfloat16),
        )
        with (
            patch.object(fused_module, "set_mla_kv_concat_q_fp8_module", module_cache),
            patch.object(fused_module, "load_jit") as load,
            patch.object(fused_module, "is_arch_support_pdl", return_value=False),
            patch.object(
                fused_module,
                "current_arch",
                return_value=SimpleNamespace(is_sm_at_least=lambda major: 9 >= major),
            ),
        ):
            for count, (world_size, page_size) in enumerate(
                ((1, 0), (2, 0), (3, 64), (8, 64), (3, 3)), start=1
            ):
                with self.subTest(world_size=world_size, page_size=page_size):
                    self.assertTrue(
                        fused_module.can_use_set_mla_kv_concat_q_fp8.__wrapped__(
                            world_size, page_size
                        )
                    )
                    self.assertEqual(load.call_count, count)
                    self.assertEqual(
                        load.call_args.args,
                        (
                            "set_mla_kv_concat_q_fp8",
                            str(world_size),
                            str(page_size),
                            "false",
                        ),
                    )
                    self.assertEqual(
                        load.call_args.kwargs["cuda_wrappers"],
                        [
                            (
                                "set_mla_kv_concat_q_fp8",
                                f"SetMlaKVConcatQFp8Kernel<{world_size}, {page_size}, false>::run",
                            )
                        ],
                    )
                    for rank in range(world_size):
                        query = fused_module.set_mla_kv_concat_q_fp8(
                            *inputs,
                            num_warps=4,
                            dcp_world_size=world_size,
                            dcp_rank=rank,
                            dcp_page_size=page_size,
                        )
                        args = load.return_value.set_mla_kv_concat_q_fp8.call_args.args
                        self.assertEqual(len(args), 9)
                        self.assertEqual(args[-2:], (4, rank))
                        self.assertIs(query, args[6])
                        self.assertEqual(query.shape, (1, 1, 576))
                        self.assertEqual(query.dtype, torch.float8_e4m3fn)
                    self.assertEqual(load.call_count, count)

    def test_backend_keeps_its_layout_after_fp8_warmup(self):
        """Ambient config changes must not reinterpret an existing backend's KV."""
        model_runner = SimpleNamespace(
            model_config=SimpleNamespace(
                num_attention_heads=8,
                get_num_kv_heads=lambda _tp: 1,
                kv_lora_rank=512,
                qk_nope_head_dim=128,
                qk_rope_head_dim=64,
                v_head_dim=512,
            ),
            kv_cache_dtype=torch.float8_e4m3fn,
            dtype=torch.bfloat16,
            page_size=64,
            req_to_token_pool=SimpleNamespace(req_to_token=torch.empty((4, 8))),
            token_to_kv_pool=SimpleNamespace(),
            device="cpu",
            max_running_requests=4,
            sliding_window_size=None,
            is_draft_worker=False,
        )
        with (
            patch.object(
                trt_module.FlashInferMLAAttnBackend, "__init__", return_value=None
            ),
            patch.object(trt_module, "_jit_fixup_module"),
            patch.object(
                trt_module, "global_cute_dsl_workspace_buffer", torch.empty(0)
            ),
            patch.object(
                trt_module,
                "make_persistent_multi_ctas_kv_counter_buffer",
                return_value=torch.empty(0),
            ),
            patch.object(
                trt_module.envs.SGLANG_ENABLE_ASYNC_ASSERT, "get", return_value=False
            ),
            patch.object(
                trt_module, "can_use_set_mla_kv_concat_q_fp8", return_value=True
            ) as warmup,
        ):
            for layout, page_size in (("token", 0), ("page", 64)):
                backend = object.__new__(TRTLLMMLABackend)
                backend.device = "cpu"
                backend.runner_ids = SimpleNamespace(is_translating=False)
                with (
                    self.subTest(layout=layout),
                    get_context().override_server_args(
                        dcp_size=3,
                        dcp_kv_layout=layout,
                        disable_chunked_prefix_cache=False,
                        speculative_num_draft_tokens=None,
                    ),
                    get_parallel().override(dcp_rank=1, attn_dcp_rank=1),
                ):
                    backend.__init__(model_runner, backend="cute-dsl")
                    self.assertTrue(backend._fused_set_kv_concat_q_fp8)
                    warmup.assert_called_with(3, page_size)
                    get_context().override(
                        "test", dcp_kv_layout="page" if layout == "token" else "token"
                    )
                    # N=3, rank=1, S=64: length 65 gives 22 token rows or 1 page row.
                    expected_length = 22 if layout == "token" else 1
                    torch.testing.assert_close(
                        backend._get_dcp_local_seq_lens(torch.tensor([65])),
                        torch.tensor([expected_length], dtype=torch.int32),
                    )
                    self.assertEqual(
                        backend._get_dcp_local_max_seq_len(65), expected_length
                    )


class TestDcpPageMetadataContracts(CustomTestCase):
    def test_eager_page_table_takes_global_lengths_and_metadata_stores_local(self):
        """Page-table creation consumes global lengths, not pre-sharded lengths."""
        backend = object.__new__(TRTLLMMLABackend)
        backend.page_size = 2
        backend.max_kv_len = 16
        backend.num_draft_tokens = 2
        backend._kv_shard_pool = None
        backend._fill_dcp_block_kv_indices = MagicMock()
        backend.runner_ids = SimpleNamespace(
            is_translating=True,
            copy_page_table=MagicMock(),
        )
        cases = (
            ("page", True, ForwardMode.DECODE, [0, 2, 3], [1, 4, 9]),
            ("token", True, ForwardMode.DECODE, [0, 1, 3], [1, 4, 9]),
            ("token", True, ForwardMode.TARGET_VERIFY, [1, 2, 4], [3, 6, 11]),
            ("token", True, ForwardMode.DRAFT_EXTEND_V2, [1, 1, 3], [3, 4, 10]),
            ("token", False, ForwardMode.DECODE, [1, 4, 9], None),
            ("token", False, ForwardMode.TARGET_VERIFY, [3, 6, 11], [3, 6, 11]),
        )
        for layout, enabled, mode, expected_local, expected_global in cases:
            backend.dcp_kv_layout = layout
            batch = SimpleNamespace(
                forward_mode=mode,
                batch_size=3,
                seq_lens=torch.tensor([1, 4, 9], dtype=torch.int32),
                seq_lens_cpu=torch.tensor([1, 4, 9]),
                req_pool_indices=torch.arange(3),
                extend_seq_lens=torch.tensor([1, 3, 2]),
                extend_seq_lens_cpu=[1, 3, 2],
                iteration_ids=None,
                ragged_verify_layout=None,
            )
            with (
                self.subTest(layout=layout, enabled=enabled, mode=mode),
                get_context().override_server_args(
                    dcp_size=3 if enabled else 1, dcp_kv_layout=layout
                ),
                get_parallel().override(dcp_rank=1 if enabled else 0),
                patch.object(
                    backend,
                    "_create_block_kv_indices",
                    wraps=backend._create_block_kv_indices,
                ) as create_table,
            ):
                backend.init_forward_metadata(batch)
                metadata = batch.decode_trtllm_mla_metadata
                torch.testing.assert_close(
                    metadata.seq_lens_k,
                    torch.tensor(expected_local, dtype=torch.int32),
                )
                if expected_global is None:
                    self.assertIsNone(metadata.global_seq_lens_k)
                else:
                    torch.testing.assert_close(
                        metadata.global_seq_lens_k,
                        torch.tensor(expected_global, dtype=torch.int32),
                    )
                torch.testing.assert_close(
                    # (plan, batch_size, max_blocks, req_pool_indices, seq_lens)
                    create_table.call_args.args[4],
                    torch.tensor(
                        expected_global
                        if expected_global is not None
                        else expected_local,
                        dtype=torch.int32,
                    ),
                    check_dtype=False,
                )
                if enabled and mode == ForwardMode.DECODE:
                    self.assertIs(metadata.global_seq_lens_k, batch.seq_lens)
                if enabled:
                    torch.testing.assert_close(
                        backend._fill_dcp_block_kv_indices.call_args.args[2],
                        metadata.seq_lens_k,
                    )

    def test_local_lengths_match_owner_enumeration(self):
        backend = object.__new__(TRTLLMMLABackend)
        for dcp_size in (2, 3, 8):
            for layout, page_size in (
                ("token", 64),
                ("page", 1),
                ("page", 2),
                ("page", 3),
                ("page", 64),
            ):
                backend.page_size = page_size
                backend.dcp_kv_layout = layout
                for rank in range(dcp_size):
                    expected = [0]
                    for position in range(3 * dcp_size * page_size + 1):
                        owner = position if layout == "token" else position // page_size
                        owned = owner % dcp_size == rank
                        expected.append(expected[-1] + owned)
                    with (
                        self.subTest(
                            layout=layout, size=dcp_size, page_size=page_size, rank=rank
                        ),
                        get_context().override_server_args(
                            dcp_size=dcp_size, dcp_kv_layout=layout
                        ),
                        get_parallel().override(dcp_rank=rank),
                    ):
                        torch.testing.assert_close(
                            backend._get_dcp_local_seq_lens(
                                torch.arange(len(expected))
                            ),
                            torch.tensor(expected, dtype=torch.int32),
                        )
                        self.assertEqual(
                            [
                                backend._get_dcp_local_max_seq_len(length)
                                for length in range(len(expected))
                            ],
                            [max(length, 1) for length in expected],
                        )

    def test_graph_metadata_refreshes_local_lengths_for_dynamic_batch(self):
        backend = object.__new__(TRTLLMMLABackend)
        backend.page_size = 2
        backend.max_kv_len = 16
        backend._fill_dcp_block_kv_indices = MagicMock()
        backend.decode_cuda_graph_kv_indices = torch.full(
            (3, backend._calc_padded_blocks(16)), -1, dtype=torch.int32
        )

        for layout in ("page", "token"):
            backend.dcp_kv_layout = layout
            backend.decode_cuda_graph_metadata = {}
            for batch_size, seq_lens, page_lens, token_lens in (
                (3, [1, 4, 9], [0, 2, 3], [0, 1, 3]),
                (2, [5, 7], [2, 2], [2, 2]),
                # Replay the existing bucket with a padded length-one row.
                (3, [8, 1, 7], [2, 0, 2], [3, 0, 2]),
            ):
                with (
                    self.subTest(layout=layout, batch_size=batch_size, lens=seq_lens),
                    get_context().override_server_args(
                        dcp_size=3, dcp_kv_layout=layout
                    ),
                    get_parallel().override(dcp_rank=1),
                ):
                    lengths = torch.tensor(seq_lens)
                    key = (batch_size, ForwardMode.DECODE)
                    if key not in backend.decode_cuda_graph_metadata:
                        backend._init_cuda_graph_metadata(
                            batch_size, ForwardMode.DECODE, "cpu"
                        )
                    metadata = backend.decode_cuda_graph_metadata[key]
                    block_storage = metadata.block_kv_indices.data_ptr()
                    lens_storage = metadata.seq_lens_k.data_ptr()
                    global_lens_storage = metadata.global_seq_lens_k.data_ptr()
                    backend._apply_cuda_graph_metadata(
                        bs=batch_size,
                        req_pool_indices=torch.arange(batch_size),
                        seq_lens=lengths,
                        forward_mode=ForwardMode.DECODE,
                    )
                    torch.testing.assert_close(
                        metadata.global_seq_lens_k,
                        torch.tensor(seq_lens, dtype=torch.int32),
                    )
                    torch.testing.assert_close(
                        metadata.seq_lens_k,
                        torch.tensor(
                            page_lens if layout == "page" else token_lens,
                            dtype=torch.int32,
                        ),
                    )
                    self.assertIs(
                        backend._fill_dcp_block_kv_indices.call_args.args[2],
                        metadata.seq_lens_k,
                    )
                    self.assertEqual(
                        metadata.block_kv_indices.data_ptr(), block_storage
                    )
                    self.assertEqual(metadata.seq_lens_k.data_ptr(), lens_storage)
                    self.assertEqual(
                        metadata.global_seq_lens_k.data_ptr(), global_lens_storage
                    )
                    self.assertEqual(
                        metadata.max_seq_len_k, 6 if layout == "page" else 5
                    )


class TestCuteDslDcpWrapperContracts(CustomTestCase):
    def test_single_rank_keeps_the_base_decode_path(self):
        backend = object.__new__(CuteDslMLABackend)
        backend._decode_with_splits = None
        expected = torch.zeros((1, 1, 1, 512))
        for layout in ("token", "page"):
            backend.dcp_kv_layout = layout
            with (
                self.subTest(layout=layout),
                get_context().override_server_args(dcp_size=1, dcp_kv_layout=layout),
                patch.object(
                    backend, "_call_trtllm_batch_decode_mla", return_value=expected
                ),
            ):
                output = backend._run_decode_kernel(
                    query=torch.zeros((1, 1, 1, 576)),
                    kv_cache=torch.empty((1, 1, 64, 576)),
                    block_tables=torch.zeros((1, 1), dtype=torch.int32),
                    seq_lens=torch.ones(1, dtype=torch.int32),
                    max_seq_len=1,
                    layer=SimpleNamespace(),
                    cp_world=1,
                    cp_rank=0,
                )
                self.assertIs(output, expected)

    def test_fixed_splits_start_under_dcp_with_gathered_head_workspace(self):
        """DCP decode attends with attn_dcp_size x local heads, so the fixed-split
        workspace must be planned for those heads; DCP must not block startup."""

        def fake_base_init(instance, *_args, **_kwargs):
            instance.num_local_heads = 64
            instance.num_decode_q_heads = 64 * get_parallel().attn_dcp_size
            instance.kv_lora_rank = 512
            instance.num_draft_tokens = None
            instance.dcp_kv_layout = "token"
            instance.workspace_buffer = torch.empty(1, dtype=torch.int8)

        model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            req_to_token_pool=SimpleNamespace(size=4),
            device="cpu",
        )
        with (
            envs.SGLANG_CUTEDSL_MLA_NUM_KV_SPLITS.override(8),
            patch.object(TRTLLMMLABackend, "__init__", fake_base_init),
            patch.object(
                splitkv_module,
                "create_cutedsl_mla_decode_with_splits",
                return_value=object(),
            ),
            patch.object(cute_module, "get_cuda_graph_max_batch_size", return_value=4),
            patch.object(cute_module, "get_eager_max_batch_size", return_value=4),
            get_context().override_server_args(dcp_size=4),
        ):
            backend = CuteDslMLABackend(model_runner)
        self.assertIsNotNone(backend._decode_with_splits)
        # 256 gathered heads span two M128 tiles; 64 local heads would fit in one.
        self.assertEqual(backend.workspace_buffer.numel(), 4 * 128 * 2 * 8 * 513 * 4)

    def test_fixed_splits_start_under_spec_with_verify_width_workspace(self):
        """Fixed splits used to refuse speculative decoding at startup. Verify
        runs num_draft_tokens queries per request, so the workspace must cover
        ceil(Q * heads / 128) tiles: Q8 x 24 heads needs two, Q1 only one."""

        def fake_base_init(instance, *_args, **_kwargs):
            instance.num_local_heads = 24
            instance.num_decode_q_heads = 24
            instance.kv_lora_rank = 512
            instance.num_draft_tokens = 8
            instance.dcp_kv_layout = "token"
            instance.workspace_buffer = torch.empty(1, dtype=torch.int8)

        model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_none=lambda: False),
            req_to_token_pool=SimpleNamespace(size=4),
            device="cpu",
        )
        with (
            envs.SGLANG_CUTEDSL_MLA_NUM_KV_SPLITS.override(4),
            patch.object(TRTLLMMLABackend, "__init__", fake_base_init),
            patch.object(
                splitkv_module,
                "create_cutedsl_mla_decode_with_splits",
                return_value=object(),
            ),
            patch.object(cute_module, "get_cuda_graph_max_batch_size", return_value=4),
            patch.object(cute_module, "get_eager_max_batch_size", return_value=4),
            get_context().override_server_args(dcp_size=1),
        ):
            backend = CuteDslMLABackend(model_runner)
        self.assertIsNotNone(backend._decode_with_splits)
        self.assertEqual(backend.workspace_buffer.numel(), 4 * 128 * 2 * 4 * 513 * 4)

    def test_fixed_splits_run_multi_query_verify_without_dcp(self):
        """A dense [B, Q>1] verify query must reach the fixed-split wrapper with
        its Q dimension intact; it used to be rejected as non-single-token."""
        backend = object.__new__(CuteDslMLABackend)
        backend.workspace_buffer = torch.empty(1, dtype=torch.int8)
        backend.kv_lora_rank = 512
        backend.qk_rope_head_dim = 64
        backend._compute_decode_bmm1_scale = lambda _layer: 1.0
        calls = []

        def fake_split_decode(**kwargs):
            calls.append(kwargs)
            return torch.zeros((2, 8, 24, 512))

        backend._decode_with_splits = fake_split_decode
        query = torch.zeros((2, 8, 24, 576))
        with get_context().override_server_args(dcp_size=1):
            backend._run_decode_kernel(
                query=query,
                kv_cache=torch.empty((1, 1, 64, 576)),
                block_tables=torch.zeros((2, 1), dtype=torch.int32),
                seq_lens=torch.full((2,), 16, dtype=torch.int32),
                max_seq_len=24,
                layer=SimpleNamespace(),
            )
            with self.assertRaises(ValueError):
                backend._run_decode_kernel(
                    query=query,
                    kv_cache=torch.empty((1, 1, 64, 576)),
                    block_tables=torch.zeros((2, 1), dtype=torch.int32),
                    seq_lens=torch.full((2,), 16, dtype=torch.int32),
                    max_seq_len=24,
                    layer=SimpleNamespace(),
                    return_lse=True,
                )
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0]["query"], query)
        self.assertNotIn("enable_dcp", calls[0])

    def _page_verify_backend(self, *, cp_interleave, num_splits):
        def stock_decode(query, cp_interleave: int = 1, **kwargs):
            pass

        def old_decode(query, **kwargs):
            pass

        decode = stock_decode if cp_interleave else old_decode
        split_decode = object()

        def fake_base_init(instance, *_args, **_kwargs):
            instance.dcp_kv_layout = "page"
            instance.num_local_heads = 12
            instance.num_decode_q_heads = 48
            instance.kv_lora_rank = 512
            instance.num_draft_tokens = 8
            instance.workspace_buffer = torch.empty(1, dtype=torch.int8)

        model_runner = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(size=4), device="cpu"
        )
        with (
            envs.SGLANG_CUTEDSL_MLA_NUM_KV_SPLITS.override(num_splits),
            patch.dict(sys.modules, _fake_flashinfer_mla_decode(decode)),
            patch.object(TRTLLMMLABackend, "__init__", fake_base_init),
            patch.object(
                splitkv_module,
                "create_cutedsl_mla_decode_with_splits",
                return_value=split_decode,
            ),
            patch.object(cute_module, "get_cuda_graph_max_batch_size", return_value=4),
            patch.object(cute_module, "get_eager_max_batch_size", return_value=4),
            get_context().override_server_args(dcp_size=4, dcp_kv_layout="page"),
        ):
            backend = CuteDslMLABackend(model_runner)
        return backend, decode, split_decode

    def test_page_verify_resolves_an_interleave_capable_kernel_at_startup(self):
        """Without cp_interleave the kernel would mask page shards as token
        shards, so an unpatched FlashInfer must fail before serving."""
        backend, decode, _ = self._page_verify_backend(cp_interleave=True, num_splits=0)
        self.assertIs(backend._page_verify_decode, decode)
        backend, _, split_decode = self._page_verify_backend(
            cp_interleave=True, num_splits=4
        )
        self.assertIs(backend._page_verify_decode, split_decode)
        with self.assertRaisesRegex(RuntimeError, "cp_interleave"):
            self._page_verify_backend(cp_interleave=False, num_splits=0)

    def test_page_verify_passes_global_causal_lengths_and_page_interleave(self):
        """Page verify used to raise for q_len > 1. Each query must be bounded by
        its global causal length while the kernel maps local keys through the
        page interleave; q_len=1 decode keeps its local-length contract."""
        backend = object.__new__(CuteDslMLABackend)
        backend.dcp_kv_layout = "page"
        backend.page_size = 64
        backend.workspace_buffer = torch.empty(1, dtype=torch.int8)
        backend.kv_lora_rank = 512
        backend.qk_rope_head_dim = 64
        backend._compute_decode_bmm1_scale = lambda _layer: 0.5
        backend._decode_with_splits = None
        calls = []

        def fake_decode(**kwargs):
            calls.append(kwargs)
            return torch.zeros((2, 8, 48, 512)), torch.zeros((2, 8, 48))

        backend._page_verify_decode = fake_decode
        local_lens = torch.tensor([64, 7], dtype=torch.int32)
        global_lens = torch.tensor([200, 71], dtype=torch.int32)
        with get_context().override_server_args(dcp_size=4, dcp_kv_layout="page"):
            backend._run_decode_kernel(
                query=torch.zeros((2, 8, 48, 576)),
                kv_cache=torch.empty((1, 1, 64, 576)),
                block_tables=torch.zeros((2, 1), dtype=torch.int32),
                seq_lens=local_lens,
                max_seq_len=64,
                layer=SimpleNamespace(),
                causal_seqs=global_lens,
                cp_world=4,
                cp_rank=2,
                return_lse=True,
            )
        self.assertEqual(len(calls), 1)
        kwargs = calls[0]
        self.assertIs(kwargs["seq_lens"], local_lens)
        self.assertIs(kwargs["causal_seqlens_kv_global"], global_lens)
        self.assertEqual(
            (
                kwargs["enable_dcp"],
                kwargs["return_lse"],
                kwargs["cp_world"],
                kwargs["cp_rank"],
                kwargs["cp_interleave"],
                kwargs["softmax_scale"],
            ),
            (True, True, 4, 2, 64, 0.5),
        )

    def test_forward_decode_derives_page_local_and_token_global_coordinates(self):
        backend = object.__new__(CuteDslMLABackend)
        backend.data_type = torch.bfloat16
        backend.q_data_type = torch.bfloat16
        backend.kv_cache_dim = 576
        backend.page_size = 2
        backend.workspace_buffer = object()
        backend.qk_nope_head_dim = 128
        backend.qk_rope_head_dim = 64
        backend.q_indptr_decode = torch.tensor([0, 1], dtype=torch.int32)
        backend.forward_decode_metadata = SimpleNamespace(
            batch_size=1,
            block_kv_indices=torch.zeros((1, 2), dtype=torch.int32),
            seq_lens_k=None,
            global_seq_lens_k=None,
            max_seq_len_k=3,
        )
        backend.token_to_kv_pool = _pool_with_key(
            torch.zeros((4, 576), dtype=torch.bfloat16)
        )
        backend.kv_lora_rank = 512
        layer = SimpleNamespace(
            layer_id=0, tp_q_head_num=1, v_head_dim=512, head_dim=576, scaling=1.0
        )
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=1,
            seq_lens=torch.tensor([8], dtype=torch.int32),
        )
        with (
            patch.object(cute_module, "get_in_autotune_dummy_run", return_value=False),
            patch.object(cute_module, "fixup_zero_kv_rows"),
        ):
            stock_calls, split_calls = [], []

            def fake_decode(**kwargs):
                stock_calls.append(kwargs)
                return torch.zeros((1, 1, 1, 512)), torch.zeros((1, 1, 1))

            def fake_split_decode(**kwargs):
                split_calls.append(kwargs)
                return torch.zeros((1, 1, 1, 512)), torch.zeros((1, 1, 1))

            # SGLANG_CUTEDSL_MLA_NUM_KV_SPLITS must keep the same DCP coordinates
            # as the stock call; neither path may silently fall back to the other.
            for use_fixed_splits, (
                layout,
                causal_seq,
                cp_world,
                cp_rank,
                cached_length,
            ) in itertools.product(
                (False, True),
                (
                    ("token", 8, 3, 1, None),
                    ("page", 2, 1, 0, None),
                    ("token", 8, 3, 1, 3),
                    ("page", 2, 1, 0, 2),
                ),
            ):
                backend._decode_with_splits = (
                    fake_split_decode if use_fixed_splits else None
                )
                backend.dcp_kv_layout = layout
                metadata = backend.forward_decode_metadata
                metadata.seq_lens_k = (
                    torch.tensor([cached_length], dtype=torch.int32)
                    if cached_length is not None
                    else None
                )
                metadata.global_seq_lens_k = (
                    forward_batch.seq_lens if cached_length is not None else None
                )
                num_stock, num_split = len(stock_calls), len(split_calls)
                with self.subTest(
                    layout=layout,
                    cached_length=cached_length,
                    use_fixed_splits=use_fixed_splits,
                ):
                    with (
                        patch.object(
                            backend,
                            "_get_dcp_local_seq_lens",
                            wraps=backend._get_dcp_local_seq_lens,
                        ) as local_lengths,
                        patch.object(
                            backend,
                            "_run_decode_kernel",
                            wraps=backend._run_decode_kernel,
                        ) as run_kernel,
                        get_context().override_server_args(
                            dcp_size=3,
                            dcp_kv_layout="page" if layout == "token" else "token",
                        ),
                        get_parallel().override(dcp_rank=1),
                        patch.object(
                            cute_module,
                            "flashinfer",
                            SimpleNamespace(
                                decode=SimpleNamespace(
                                    trtllm_batch_decode_with_kv_cache_mla=fake_decode
                                )
                            ),
                            create=True,
                        ),
                    ):
                        backend.forward_decode(
                            torch.zeros((1, 576), dtype=torch.bfloat16),
                            torch.empty(0),
                            torch.empty(0),
                            layer,
                            forward_batch,
                            save_kv_cache=False,
                        )
                    self.assertEqual(
                        local_lengths.call_count, int(cached_length is None)
                    )
                    self.assertEqual(run_kernel.call_args.kwargs["cp_world"], 3)
                    self.assertEqual(run_kernel.call_args.kwargs["cp_rank"], 1)
                    torch.testing.assert_close(
                        run_kernel.call_args.kwargs["causal_seqs"],
                        forward_batch.seq_lens,
                    )
                    self.assertEqual(
                        (len(stock_calls) - num_stock, len(split_calls) - num_split),
                        (0, 1) if use_fixed_splits else (1, 0),
                    )
                    kwargs = (split_calls if use_fixed_splits else stock_calls)[-1]
                    self.assertTrue(kwargs["enable_dcp"])
                    self.assertTrue(kwargs["return_lse"])
                    torch.testing.assert_close(
                        kwargs["seq_lens"],
                        torch.tensor([2 if layout == "page" else 3], dtype=torch.int32),
                    )
                    if cached_length is not None:
                        self.assertEqual(
                            kwargs["seq_lens"].data_ptr(),
                            metadata.seq_lens_k.data_ptr(),
                        )
                    self.assertEqual(kwargs["cp_world"], cp_world)
                    self.assertEqual(kwargs["cp_rank"], cp_rank)
                    torch.testing.assert_close(
                        kwargs["causal_seqlens_kv_global"],
                        torch.tensor([causal_seq], dtype=torch.int32),
                    )
                    if layout == "page":
                        self.assertIs(
                            kwargs["causal_seqlens_kv_global"], kwargs["seq_lens"]
                        )
                    elif cached_length is not None:
                        self.assertEqual(
                            kwargs["causal_seqlens_kv_global"].data_ptr(),
                            metadata.global_seq_lens_k.data_ptr(),
                        )


class TestPrefillCpWithDcpAlignment(CustomTestCase):
    """Prefill CP with DCP stores KV through the widened-slot owner filter,
    which matches the position rule only when pages and prefixes are
    dcp_size-aligned; a misaligned batch must fail loudly, not store KV on
    the wrong rank."""

    @staticmethod
    def _check(prefix_lens, *, dcp_size=8, page_size=64):
        from sglang.srt.layers.dcp import planner

        with patch.object(
            planner, "get_schedule", return_value=SimpleNamespace(page_size=page_size)
        ):
            planner._check_prefill_cp_with_dcp_alignment(prefix_lens, dcp_size)

    def test_aligned_prefixes_pass(self):
        self._check([0, 64, 128])

    def test_a_misaligned_prefix_is_refused(self):
        with self.assertRaisesRegex(AssertionError, r"\[60\]"):
            self._check([64, 60])

    def test_a_page_size_off_the_dcp_grid_is_refused(self):
        with self.assertRaisesRegex(AssertionError, "page_size"):
            self._check([0], dcp_size=8, page_size=4)


class TestDcpWholeBatchRows(CustomTestCase):
    """Prefill CP leaves out the requests a rank has no query rows for, but the
    DCP KV gather is collective: every rank must hand in its owned rows of the
    whole batch, in batch order, or the gathered KV is mismatched across ranks.
    Request 0 holds 4 tokens (1 cached, 3 new): its new tokens give query rows
    to ranks 0-2 only, yet rank 3 owns position 3 and must still contribute it."""

    DCP = 4

    def test_every_rank_contributes_rows_of_every_request(self):
        from sglang.srt.layers.attention.dsa_backend import _DcpFullBatch

        lens = torch.tensor([4, 9])
        # Widened slots: request 0 on page 1, request 1 on page 2 (16 per page).
        page_table = torch.zeros((2, 9), dtype=torch.int64)
        page_table[0, :4] = torch.arange(16, 20)
        page_table[1, :9] = torch.arange(32, 41)
        batch = _DcpFullBatch(page_table=page_table, seq_lens=lens, seq_lens_cpu=lens)
        for rank in range(self.DCP):
            with (
                self.subTest(rank=rank),
                get_context().override_server_args(dcp_size=self.DCP),
                get_parallel().override(dcp_rank=rank, attn_dcp_rank=rank),
            ):
                expected = [
                    slot // self.DCP
                    for row, n in ((0, 4), (1, 9))
                    for slot in page_table[row, :n].tolist()
                    if slot % self.DCP == rank
                ]
                rows = batch.local_kv_rows(self.DCP).tolist()
                self.assertEqual(rows, expected)
                if rank == 3:
                    self.assertIn(19 // self.DCP, rows)


if __name__ == "__main__":
    unittest.main()
