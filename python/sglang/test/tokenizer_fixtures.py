"""Local tokenizer, detokenizer and transport fixtures without service endpoints."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.runtime_context import get_context


def make_tokenizer_manager(args, *, hf_config=None):
    from sglang.srt.managers import tokenizer_manager

    model = SimpleNamespace(
        is_generation=True,
        is_multimodal=False,
        is_embedding_gemma=False,
        hf_config=hf_config or SimpleNamespace(architectures=["LlamaForCausalLM"]),
        joint_head_config=None,
        pointer_head=None,
    )
    ports = SimpleNamespace(tokenizer_ipc_name=None, scheduler_input_ipc_name=None)
    with (
        patch.object(
            tokenizer_manager.ModelConfig, "from_server_args", return_value=model
        ),
        patch.object(tokenizer_manager.zmq.asyncio, "Context", return_value=None),
        patch.object(tokenizer_manager, "get_zmq_socket", return_value=None),
        patch.object(
            tokenizer_manager, "create_load_snapshot_reader", return_value=None
        ),
    ):
        return tokenizer_manager.TokenizerManager(args, ports)


@contextmanager
def tokenizer_manager_scope(*, published_args=None, **options):
    from sglang.test.test_utils import published_topology

    scope = (
        published_topology(role="tokenizer", skip_tokenizer_init=True, **options)
        if published_args is None
        else nullcontext(published_args)
    )
    with scope as args:
        manager = make_tokenizer_manager(args)
        try:
            yield manager
        finally:
            manager._request_preprocessor_executor.shutdown(wait=True)


def make_detokenizer(tokenizer, disable_batch_decode):
    from sglang.srt.managers import detokenizer_manager

    ports = SimpleNamespace(detokenizer_ipc_name=None, tokenizer_ipc_name=None)
    with (
        get_context().override_server_args(
            disable_tokenizer_batch_decode=disable_batch_decode
        ) as args,
        patch.object(detokenizer_manager, "get_tokenizer", return_value=tokenizer),
        patch.object(detokenizer_manager.zmq, "Context", return_value=None),
        patch.object(detokenizer_manager, "get_zmq_socket", return_value=None),
    ):
        return detokenizer_manager.DetokenizerManager(args, ports)


def make_ipc_proxy(*, total_consumer_count=1):
    import torch

    from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy

    # Only the transport metadata crosses this boundary. No CUDA mapping is opened.
    data = torch.empty(1, 2)
    return CudaIpcTensorTransportProxy(
        data,
        data,
        pool_ipc_handle=None,
        pool_byte_offset=0,
        ready_byte_offset=8,
        ack_byte_offset=12,
        generation=1,
        total_consumer_count=total_consumer_count,
        use_pool_handle_cache=False,
    )
