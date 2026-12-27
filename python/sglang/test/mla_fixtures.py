from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import flashinfer_mla_backend as flash_module
from sglang.srt.layers.attention import trtllm_mla_backend as trt_module
from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend
from sglang.srt.runtime_context import get_context


def make_mla_backend(
    backend_cls=TRTLLMMLABackend,
    *,
    page_size=64,
    heads=8,
    max_bs=4,
    draft_tokens=None,
    kv_dtype=torch.bfloat16,
    pool=None,
    dcp_size=1,
    layout="token",
    **kwargs,
):
    """Run decode setup on CPU with a tiny workspace and no FlashInfer kernels."""
    runner = SimpleNamespace(
        model=torch.nn.Module(),
        model_config=SimpleNamespace(
            num_attention_heads=heads,
            get_num_kv_heads=lambda _tp: 1,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=512,
            scaling=1.0,
        ),
        kv_cache_dtype=kv_dtype,
        dtype=torch.bfloat16,
        page_size=page_size,
        req_to_token_pool=SimpleNamespace(
            size=max_bs,
            row_width=16,
            req_to_token=torch.zeros((max_bs, 16), dtype=torch.int32),
        ),
        token_to_kv_pool=pool if pool is not None else SimpleNamespace(),
        runner_ids=SimpleNamespace(is_translating=False),
        device="cpu",
        max_running_requests=max_bs,
        sliding_window_size=None,
        is_draft_worker=False,
    )
    workspace = torch.empty(1, dtype=torch.int8)
    with (
        get_context().override_server_args(
            dcp_size=dcp_size,
            dcp_kv_layout=layout,
            speculative_num_draft_tokens=draft_tokens,
        ),
        patch.object(flash_module, "get_buffer", lambda name, allocate: workspace),
        patch.multiple(
            flash_module,
            create=True,
            BatchPrefillWithRaggedKVCacheWrapper=lambda *args, **kwargs: object(),
            BatchMLAPagedAttentionWrapper=lambda *args, **kwargs: object(),
        ),
        patch.object(trt_module, "_jit_fixup_module", lambda dtype: None),
        patch.object(trt_module, "global_cute_dsl_workspace_buffer", workspace),
        patch.object(trt_module, "get_buffer", lambda name, allocate: workspace),
        patch.object(
            trt_module,
            "make_persistent_multi_ctas_kv_counter_buffer",
            return_value=torch.empty(0),
        ),
        envs.SGLANG_ENABLE_ASYNC_ASSERT.override(False),
    ):
        return backend_cls(runner, skip_prefill=True, **kwargs)
