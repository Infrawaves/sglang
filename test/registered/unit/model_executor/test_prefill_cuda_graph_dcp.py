"""Breakable prefill CUDA graphs under decode context parallelism.

Replay re-runs the break functions with their capture-time arguments, so the
DCP extend gather must take the live batch from the forward context, and the
runner must hand every replayed batch a gather buffer planned for that batch,
so prefix hits replay too.

    python -m pytest test/registered/unit/model_executor/test_prefill_cuda_graph_dcp.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.srt.layers.dcp.metadata import DecodeContextParallelMetadata
from sglang.srt.model_executor import input_buffers
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_utils.forward_batch import set_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

KV_LORA_RANK = 4
ROPE_DIM = 2


def _metadata(num_tokens):
    return DecodeContextParallelMetadata(
        dcp_kv_indptr=torch.zeros(2, dtype=torch.int32),
        dcp_kv_buffer=torch.zeros((num_tokens, 1, KV_LORA_RANK + ROPE_DIM)),
        dcp_kv_indices=torch.arange(num_tokens, dtype=torch.int32),
        dcp_local_prefix_kv_indices=torch.zeros(0, dtype=torch.int32),
        dcp_extend_prefix_lens_sum=0,
    )


def _batch(num_tokens, prefix_lens):
    return SimpleNamespace(
        batch_size=len(prefix_lens),
        input_ids=torch.zeros(num_tokens, dtype=torch.int64),
        input_embeds=None,
        replace_embeds=None,
        bidir_blocks=None,
        forward_mode=SimpleNamespace(is_target_verify=lambda: False),
        capture_hidden_mode=CaptureHiddenMode.NULL,
        global_num_tokens_cpu=None,
        return_logprob=False,
        contains_mm_inputs=lambda: False,
        extend_prefix_lens_cpu=prefix_lens,
        extend_prefix_lens=torch.tensor(prefix_lens),
        seq_lens=torch.tensor([num_tokens]),
        extend_seq_lens=torch.tensor([num_tokens]),
        req_pool_indices=torch.zeros(1, dtype=torch.int64),
        seq_lens_sum=num_tokens,
        attn_dcp_metadata=None,
    )


def _runner(dcp_active, *, is_full_backend=False, dcp_extend_active=None):
    config = CudaGraphConfig(
        prefill=PhaseConfig(
            backend=Backend.FULL if is_full_backend else Backend.BREAKABLE,
            bs=[8, 32],
            full_prefill_max_req=4,
        )
    )
    with (
        get_context().override_server_args(
            cuda_graph_config=config,
            disable_chunked_prefix_cache=True,
            dcp_size=2 if dcp_active else 1,
        ) as server_args,
        get_parallel().override(tp_group=SimpleNamespace(barrier=lambda: None)),
        patch.object(input_buffers, "_forward_input_buffer_pool", {}),
        patch.object(PrefillCudaGraphRunner, "capture", lambda self: None),
    ):
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList()
        model.prepare_context_parallel_metadata_for_dcp = lambda *args: None
        mr = SimpleNamespace(
            device="cpu",
            model=model,
            dtype=torch.float32,
            kv_cache_dtype=torch.float32,
            model_config=SimpleNamespace(
                is_multimodal=False,
                hf_config=SimpleNamespace(
                    model_type="deepseek_v3", architectures=["DeepseekV3ForCausalLM"]
                ),
                hidden_size=8,
            ),
            req_to_token_pool=SimpleNamespace(
                size=4,
                row_width=64,
                req_to_token=torch.zeros((4, 64), dtype=torch.int32),
            ),
            token_to_kv_pool=SimpleNamespace(
                layer_router=SimpleNamespace(routes_to=lambda kind: False),
                get_kv_buffer_shape=lambda: (
                    torch.Size([64, 1, KV_LORA_RANK + ROPE_DIM]),
                    None,
                ),
            ),
            runner_ids=SimpleNamespace(is_translating=False),
            server_args=server_args,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            is_draft_worker=False,
            is_generation=True,
            lora_manager=None,
            pp_group=SimpleNamespace(is_first_rank=True),
            get_pp_proxy_topk_size=lambda: 0,
            get_pp_proxy_residual_num_blocks=lambda: 0,
            get_pp_proxy_dspark_hidden_size=lambda: 0,
            attn_tp_sequence_sharded=lambda: False,
            attention_layers=[],
            mha_companion_layers=[],
            moe_layers=[],
            moe_fusions=[],
        )
        mr.attn_backend = TorchNativeAttnBackend(mr)
        runner = PrefillCudaGraphRunner(mr)
    if dcp_extend_active is not None:
        runner._dcp_extend_active = dcp_extend_active
    return runner


class TestDcpAdmission(CustomTestCase):
    def test_prefix_hits_replay_under_dcp(self):
        runner = _runner(dcp_active=True)
        self.assertTrue(runner.can_run_graph(_batch(8, [0])))
        self.assertTrue(runner.can_run_graph(_batch(8, [4])))

    def test_full_backend_rejects_dcp(self):
        self.assertTrue(
            _runner(dcp_active=False, is_full_backend=True).can_run_graph(
                _batch(8, [0])
            )
        )
        for runner in (
            _runner(dcp_active=True, is_full_backend=True, dcp_extend_active=False),
            _runner(dcp_active=False, is_full_backend=True, dcp_extend_active=True),
        ):
            self.assertFalse(runner.can_run_graph(_batch(8, [0])))
            self.assertFalse(runner.can_run_graph(_batch(8, [4])))


class TestDcpExtendActiveResolution(CustomTestCase):
    def test_active_for_breakable_non_dsa_mla(self):
        runner = _runner(dcp_active=True)
        self.assertTrue(runner._resolve_dcp_extend_active())

    def test_inactive_for_full_backend(self):
        runner = _runner(dcp_active=True, is_full_backend=True)
        self.assertFalse(runner._resolve_dcp_extend_active())

    def test_inactive_for_dsa_and_hybrid_wrapped_dsa(self):
        runner = _runner(dcp_active=True)
        mr = runner.model_runner
        mr.page_size = 64
        mr.hisparse_coordinator = None
        mr.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["DeepseekV32ForCausalLM"],
                index_topk=16,
                model_type="deepseek_v32",
            ),
            num_attention_heads=16,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )
        mr.token_to_kv_pool = SimpleNamespace(
            dsa_kv_cache_store_fp8=False,
            kv_scale_ue8m0=False,
            kv_cache_dim=576,
            dtype=torch.bfloat16,
        )
        linear_backend = SimpleNamespace(
            needs_cpu_seq_lens=False, supports_prefill_graph_extend=lambda: False
        )
        with (
            get_context().override_server_args(
                dcp_size=2,
                cuda_graph_config=CudaGraphConfig(
                    prefill=PhaseConfig(backend=Backend.BREAKABLE)
                ),
            ),
            get_parallel().override(attn_dcp_rank=0),
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
        ):
            dsa = DeepseekSparseAttnBackend(mr)
            split = HybridAttnBackend(mr, dsa, mr.attn_backend)
            linear = HybridLinearAttnBackend(dsa, linear_backend, [0])
            nested = HybridLinearAttnBackend(split, linear_backend, [0])
        for attn_backend in (dsa, linear, split, nested):
            mr.attn_backend = attn_backend
            self.assertTrue(runner._attn_backend_is_dsa)
            self.assertFalse(runner._resolve_dcp_extend_active())


class TestDcpReplayMetadata(CustomTestCase):
    def test_replay_uses_the_live_plan(self):
        runner = _runner(dcp_active=True)
        planned = []

        def plan(*args):
            planned.append(_metadata(num_tokens=5))
            return planned[-1]

        runner.model_runner.model.prepare_context_parallel_metadata_for_dcp = plan
        live = _batch(5, [0])
        static = _batch(8, [0])
        runner._prepare_forward_metadata_for_replay(live, static, ShapeKey(size=8))

        self.assertEqual(len(planned), 1)
        self.assertIs(static.attn_dcp_metadata, live.attn_dcp_metadata)
        self.assertIs(static.attn_dcp_metadata, planned[0])

    def test_replay_skips_plan_when_dcp_extend_inactive(self):
        runner = _runner(dcp_active=True, dcp_extend_active=False)
        planned = []
        runner.model_runner.model.prepare_context_parallel_metadata_for_dcp = (
            lambda *args: planned.append(args)
        )
        live = _batch(5, [4])
        static = _batch(8, [4])
        runner._prepare_forward_metadata_for_replay(live, static, ShapeKey(size=8))

        self.assertEqual(planned, [])
        self.assertIsNone(live.attn_dcp_metadata)
        self.assertIsNone(static.attn_dcp_metadata)


class TestDcpExtendGatherBreak(CustomTestCase):
    def test_gather_writes_the_forward_context_batch(self):
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
            bcg_dcp_extend_kv_gather,
        )

        capture_batch = _batch(8, [0])
        capture_batch.attn_dcp_metadata = _metadata(8)
        live_batch = _batch(5, [0])
        live_batch.attn_dcp_metadata = _metadata(5)
        k_nope = torch.ones((8, 1, KV_LORA_RANK))
        k_pe = torch.full((8, 1, ROPE_DIM), 2.0)
        with set_forward_batch(live_batch), prefill_graph_scope(full_graph=False):
            # Replay re-supplies the capture-time batch as the argument.
            bcg_dcp_extend_kv_gather(
                None, None, capture_batch, KV_LORA_RANK, k_nope, k_pe
            )
        self.assertTrue(
            torch.all(
                live_batch.attn_dcp_metadata.dcp_kv_buffer[..., :KV_LORA_RANK] == 1.0
            )
        )
        self.assertTrue(
            torch.all(
                live_batch.attn_dcp_metadata.dcp_kv_buffer[..., KV_LORA_RANK:] == 2.0
            )
        )
        self.assertTrue(torch.all(capture_batch.attn_dcp_metadata.dcp_kv_buffer == 0.0))


if __name__ == "__main__":
    unittest.main()
