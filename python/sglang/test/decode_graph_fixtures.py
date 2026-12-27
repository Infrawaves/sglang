"""Construct decode graph runners on CPU without capturing CUDA graphs."""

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
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def make_decode_runner(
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
