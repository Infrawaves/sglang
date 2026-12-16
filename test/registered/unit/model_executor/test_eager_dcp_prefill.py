import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.dcp import layout, planner
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import eager_runner, prefill_cuda_graph_runner
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.models.kimi_k3 import (
    KimiK3LinearForCausalLM,
    KimiK31ForConditionalGeneration,
)
from sglang.srt.runtime_context import create_context, get_parallel, use_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

DCP_SIZE = 8
DCP_RANK = 3
KV_DIM = 576


class ObserveKvAllocations(TorchDispatchMode):
    def __init__(self):
        self.shapes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.empty.memory_format and tuple(args[0][1:]) == (
            1,
            KV_DIM,
        ):
            self.shapes.append(tuple(args[0]))
        return func(*args, **(kwargs or {}))


def _batch(prefix, extend=1, mode=ForwardMode.EXTEND):
    n = prefix + extend
    return ForwardBatch(
        forward_mode=mode,
        batch_size=1,
        input_ids=torch.zeros(extend, dtype=torch.long),
        positions=torch.arange(prefix, n),
        out_cache_loc=torch.arange(prefix, n),
        req_pool_indices=torch.zeros(1, dtype=torch.long),
        seq_lens=torch.tensor([n], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([n]),
        seq_lens_sum=n,
        extend_num_tokens=extend,
        extend_seq_lens=torch.tensor([extend], dtype=torch.int32),
        extend_seq_lens_cpu=[extend],
        extend_prefix_lens=torch.tensor([prefix], dtype=torch.int32),
        extend_prefix_lens_cpu=[prefix],
    )


class _KimiText(KimiK3LinearForCausalLM):
    def __init__(self):
        torch.nn.Module.__init__(self)

    def forward(self, input_ids, positions, batch):
        return batch.attn_dcp_metadata


class _KimiMultimodal(KimiK31ForConditionalGeneration):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.language_model = _KimiText()

    forward = _KimiText.forward


def _copy_prefix(table, pool_ids, starts, lengths, cu, out, stride):
    for i, (start, length) in enumerate(zip(starts, lengths)):
        out[cu[i] : cu[i] + length] = table[pool_ids[i], start : start + length]


def _build_gather_ids(
    indptr, extends, cu_extends, prefixes, cu_prefixes, out, total_prefix, size
):
    for i, (prefix, extend) in enumerate(zip(prefixes, extends)):
        start = int(indptr[i])
        out[start : start + prefix] = torch.arange(
            cu_prefixes[i], cu_prefixes[i] + prefix
        )
        start += prefix
        out[start : start + extend] = torch.arange(
            total_prefix + cu_extends[i], total_prefix + cu_extends[i] + extend
        )


class TestEagerDcpPrefill(CustomTestCase):
    def setUp(self):
        super().setUp()
        ctx = create_context(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                tp_size=8,
                dcp_size=8,
                dsa_prefill_backend="prims_ts",
            ),
            role="test",
        )
        for scope in (
            use_context(ctx),
            envs.SGLANG_EAGER_INPUT_NO_COPY.override(True),
            envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.override(128),
            patch.object(layout, "_dsa_shards_index_k", False),
            # The Triton launch boundary is the only planner work replaced on CPU.
            patch.object(
                eager_runner,
                "create_chunked_prefix_cache_kv_indices",
                {(1,): _copy_prefix},
            ),
            patch.object(
                prefill_cuda_graph_runner,
                "create_chunked_prefix_cache_kv_indices",
                {(1,): _copy_prefix},
            ),
            patch.object(planner, "create_dcp_kv_indices", {(1,): _build_gather_ids}),
        ):
            self.enterContext(scope)
        self.enterContext(
            get_parallel().override(attn_dcp_rank=DCP_RANK, dcp_rank=DCP_RANK)
        )
        self.ctx = ctx
        layout.set_dsa_shards_index_k()

    def _runner(
        self,
        *,
        model_type=_KimiMultimodal,
        is_draft=False,
        has_dsa=True,
        supports_mha=False,
        prefill_backend="dsa",
        dsa_impl="prims_ts",
    ):
        architecture = (
            "KimiK31ForConditionalGeneration"
            if model_type is _KimiMultimodal
            else "KimiK3LinearForCausalLM"
        )
        model = model_type()
        model.shared_experts_config = None
        config = SimpleNamespace(
            architectures=[architecture], index_topk=2048 if has_dsa else None
        )
        # Keep real MHA/MLA routing while omitting the GPU metadata kernels.
        leaf = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
        leaf.dsa_prefill_impl = dsa_impl
        leaf.enable_auto_select_prefill_impl = False
        leaf.supports_mha_one_shot = supports_mha
        leaf._is_in_tc_piecewise_cuda_graph = lambda: False
        leaf._is_in_breakable_cuda_graph = lambda: False
        leaf._is_blackwell = lambda: True
        leaf._get_device_sm = lambda: 100
        leaf.hisparse_coordinator = None
        leaf.token_to_kv_pool = SimpleNamespace(dtype=torch.float8_e4m3fn)
        backend = SimpleNamespace(
            init_forward_metadata=leaf.set_dsa_prefill_impl,
            resolve_prefill_shared_read_ends=lambda *a, **kw: None,
            runner_ids=SimpleNamespace(translate_dcp_read_ids=lambda x: x // DCP_SIZE),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(8192, dtype=torch.int32).view(1, -1)
            ),
            token_to_kv_pool=SimpleNamespace(
                get_kv_buffer_shape=lambda: (torch.Size([1024, 1, KV_DIM]), None)
            ),
            skips_prefill_metadata_on_idle_dp_rank=False,
        )
        runner = eager_runner.EagerRunner.__new__(eager_runner.EagerRunner)
        runner._dcp_prefill_memory_log = None
        runner.model_runner = SimpleNamespace(
            model=model,
            model_config=SimpleNamespace(hf_config=config),
            attn_backend=backend,
            prefill_attention_backend_str=prefill_backend,
            is_draft_worker=is_draft,
            kv_cache_dtype=torch.float8_e4m3fn,
            device="cpu",
            device_timer=None,
            _extend_forward_kwargs=lambda *args: {},
        )
        return runner, leaf

    def _metadata_runner(self, *, dsa_impl="prims_ts"):
        runner, leaf = self._runner(supports_mha=True, dsa_impl=dsa_impl)
        backend = runner.model_runner.attn_backend
        leaf.device = "cpu"
        leaf.attn_dcp_size = get_parallel().attn_dcp_size
        leaf.physical_page_size = 64
        leaf.kv_cache_dim = KV_DIM
        leaf.real_page_span = leaf.physical_page_size * leaf.attn_dcp_size
        leaf._kv_shard_pool = None
        leaf._dcp_prefill_window_rows = None
        leaf.dsa_index_kpool = 1
        leaf.dsa_index_topk = 2048
        leaf.dsa_topk_backend = DSATopKBackend.SGL_KERNEL
        self.enterContext(
            patch(
                "sglang.kernels.ops.attention.dsv4.topk.plan_topk_v2",
                lambda lengths: lengths.new_empty(len(lengths) + 1, 2),
            )
        )
        leaf.dsa_kv_cache_store_fp8 = False
        leaf.use_fused_topk = True
        leaf._arange_buf = torch.arange(1024, dtype=torch.int32)
        leaf.req_to_token_pool = backend.req_to_token_pool
        leaf.token_to_kv_pool.size = 1024
        leaf.token_to_kv_pool.page_size = leaf.physical_page_size
        backend.init_forward_metadata = leaf.init_forward_metadata
        return runner, leaf

    def _execute(self, runner, batch, budget=1):
        with (
            ObserveKvAllocations() as allocs,
            envs.SGLANG_DSA_DCP_PREFILL_KV_RECV_BUDGET_MB.override(budget),
            forward_context(
                ForwardContext(attn_backend=runner.model_runner.attn_backend)
            ),
        ):
            metadata = runner.execute(batch)
        return metadata, allocs.shapes

    def test_large_sharded_prims_ts_extend_does_not_allocate_generic_kv(self):
        """Cached context beyond the attention budget must not allocate a second full KV payload during runner planning."""
        for model_type in (_KimiMultimodal, _KimiText):
            with self.subTest(model_type=model_type):
                runner, leaf = self._runner(model_type=model_type, supports_mha=True)
                batch = _batch(prefix=4096)
                metadata, shapes = self._execute(runner, batch)
                self.assertFalse(leaf.use_mha)
                self.assertEqual(shapes, [])
                self.assertIsNone(metadata.dcp_kv_buffer)

    def test_rank_major_prefill_defers_flattening_until_seed_export(self):
        """Fresh and cached prefills need only stripe rows, even with a partial last stripe."""
        runner, leaf = self._metadata_runner()
        # Reverse two widened allocator pages so logical IDs differ from slots.
        table = torch.arange(1024, dtype=torch.int32).view(2, 512).flip(0)
        leaf.req_to_token_pool.req_to_token = table.view(1, -1)
        for prefix in (0, 512):
            with self.subTest(prefix=prefix):
                batch = _batch(prefix=prefix, extend=521 - prefix)
                plan, shapes = self._execute(runner, batch)
                self.assertEqual(shapes, [])
                self.assertIsNone(plan.dcp_kv_buffer)
                metadata = leaf.forward_metadata
                self.assertIsNone(metadata.page_table_1_flattened)
                self.assertEqual(metadata.dcp_rank_starts.tolist(), [0, 66])
                self.assertEqual(
                    metadata.dcp_local_kv_rows.tolist(), list(range(64, 128)) + [0, 1]
                )
                ids = torch.tensor([[0, 511, 512, 520, -1]], dtype=torch.int32)
                seed = leaf.prepare_mtp_seed_indices(ids, batch.forward_mode)
                self.assertEqual(seed.tolist(), [[512, 1023, 0, 8, -1]])

    def test_short_kv_requires_page_rounded_savings_and_one_receive(self):
        runner, leaf = self._metadata_runner()
        # 81 live queries pay for exactly nine pages at half the remap size.
        for n, extend, window, reorder in (
            (576, 81, None, True),
            (577, 89, None, False),
            (577, 90, 64, False),
        ):
            with self.subTest(n=n, extend=extend, window=window):
                leaf._dcp_prefill_window_rows = window
                batch = _batch(prefix=n - extend, extend=extend)
                batch.global_num_tokens_cpu = [extend + 1]
                self._execute(runner, batch)
                metadata = leaf.forward_metadata
                self.assertEqual(len(metadata.dsa_cache_seqlens_int32), extend + 1)
                self.assertEqual(metadata.dcp_logical_kv_rows is not None, reorder)
                self.assertEqual(metadata.dcp_prefill_groups is not None, window == 64)

    def test_request_major_prefill_keeps_only_rank_owned_rows(self):
        self.ctx.override("test", dsa_prefill_backend="trtllm")
        runner, leaf = self._metadata_runner(dsa_impl="trtllm")
        self._execute(runner, _batch(prefix=512, extend=9))
        metadata = leaf.forward_metadata
        self.assertIsNone(metadata.dcp_rank_starts)
        self.assertEqual(metadata.page_table_1_flattened.tolist(), list(range(521)))
        self.assertEqual(metadata.dcp_local_kv_rows.tolist(), list(range(65)))

    def test_non_dcp_fp8_mha_flattens_only_cached_prefixes(self):
        with get_parallel().override(
            dcp_size=1, attn_dcp_size=1, dcp_rank=0, attn_dcp_rank=0, dcp_enabled=False
        ):
            runner, leaf = self._metadata_runner()
            for prefix in (64, 0):
                with self.subTest(prefix=prefix):
                    self._execute(runner, _batch(prefix=prefix))
                    self.assertTrue(leaf.use_mha)
                    metadata = leaf.forward_metadata
                    self.assertIsNone(metadata.dcp_local_kv_rows)
                    if prefix:
                        self.assertEqual(
                            metadata.page_table_1_flattened.tolist(), list(range(65))
                        )
                    else:
                        self.assertIsNone(metadata.page_table_1_flattened)

    def test_short_mha_keeps_local_prefix_ids(self):
        runner, leaf = self._metadata_runner()
        metadata, shapes = self._execute(runner, _batch(prefix=64))
        self.assertTrue(leaf.use_mha)
        self.assertEqual(
            leaf.forward_metadata.page_table_1_flattened.tolist(), list(range(65))
        )
        self.assertEqual(metadata.dcp_local_prefix_kv_indices.tolist(), list(range(8)))
        self.assertEqual(metadata.dcp_kv_indptr.tolist(), [0, 65])
        self.assertEqual(metadata.dcp_kv_indices.tolist(), list(range(65)))
        self.assertEqual(shapes, [])

    def test_eager_fallbacks_keep_the_generic_payload(self):
        for case, runner_kwargs, mode, budget in (
            ("opt-out", {}, ForwardMode.EXTEND, 0),
            ("non-DSA model", {"has_dsa": False}, ForwardMode.EXTEND, 1),
            ("dense backend", {"prefill_backend": "flashinfer"}, ForwardMode.EXTEND, 1),
            ("draft worker", {"is_draft": True}, ForwardMode.EXTEND, 1),
            ("speculative extend", {}, ForwardMode.DRAFT_EXTEND_V2, 1),
            ("other sparse backend", {"dsa_impl": "trtllm"}, ForwardMode.EXTEND, 1),
        ):
            with self.subTest(case=case):
                dsa_impl = runner_kwargs.get("dsa_impl", "prims_ts")
                self.ctx.override("test", dsa_prefill_backend=dsa_impl)
                runner, _ = self._runner(**runner_kwargs)
                metadata, shapes = self._execute(
                    runner, _batch(prefix=64, mode=mode), budget
                )
                self.assertEqual(shapes, [(65, 1, KV_DIM)])
                self.assertEqual(metadata.dcp_kv_buffer.shape, shapes[0])

    def test_generic_graph_plan_keeps_the_default_kv_payload(self):
        eager, _ = self._runner(has_dsa=False, prefill_backend="flashinfer")
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.model_runner = eager.model_runner
        with envs.SGLANG_DSA_DCP_PREFILL_KV_RECV_BUDGET_MB.override(1):
            plan = runner._plan_dcp_metadata(_batch(prefix=0, extend=5))
        self.assertEqual(plan.dcp_kv_buffer.shape, (5, 1, KV_DIM))
        self.assertEqual(plan.dcp_kv_indices.tolist(), list(range(5)))


if __name__ == "__main__":
    unittest.main()
