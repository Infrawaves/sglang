"""CPU fixtures for encoder dispatch, transfer, and multimodal preprocessing."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.kimi_k3 import KimiK3Config
from sglang.srt.disaggregation.encoder import server as encoder_server
from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor
from sglang.srt.disaggregation.encoder.receiver import (
    EncoderBootstrapServer,
    MMReceiverHTTP,
)
from sglang.srt.disaggregation.encoder.server import MMEncoder
from sglang.srt.multimodal.encoder_preprocessing import EncoderMediaProcessorConfig
from sglang.srt.runtime_context import create_context, use_context
from sglang.srt.server_args import ServerArgs


@patch.dict("os.environ", SGLANG_HOST_IP="127.0.0.1")
def make_receiver(
    request,
    urls=None,
    router_url=None,
    *,
    bootstrap=None,
    timeout=10.0,
    backend="zmq_to_tokenizer",
):
    args = ServerArgs(
        model_path="dummy",
        device="cpu",
        host="127.0.0.1",
        encoder_transfer_backend=backend,
        encoder_router_url=router_url,
    )
    with use_context(create_context(args, role="tokenizer")):
        receiver = MMReceiverHTTP(
            args,
            encode_urls=urls if urls is not None else [],
            bootstrap_server=bootstrap,
        )
    request.addfinalizer(receiver.context.destroy)
    request.addfinalizer(receiver.scheduler_context.destroy)
    receiver.recv_timeout = timeout
    return receiver


def make_bootstrap(
    urls, *, server_cls=EncoderBootstrapServer, health_check_interval=10.0, **kwargs
):
    # Keep registration and health state real without launching uvicorn.
    with patch.object(server_cls, "_run_server", lambda self: None):
        server = server_cls(
            "127.0.0.1",
            0,
            urls=urls,
            health_check_interval=health_check_interval,
            **kwargs,
        )
    server.thread.join()
    return server


def make_tokenizer_manager(request):
    # Each case supplies its own processor and scheduler channel.
    args = ServerArgs(
        model_path="dummy",
        device="cpu",
        skip_tokenizer_init=True,
        mm_feature_transport="cpu",
    )
    from sglang.test.tokenizer_fixtures import make_tokenizer_manager as make_manager

    with use_context(create_context(args, role="tokenizer")):
        manager = make_manager(
            args,
            hf_config=KimiK3Config(architectures=["KimiK3ForConditionalGeneration"]),
        )
    request.addfinalizer(manager._request_preprocessor_executor.shutdown)
    return manager


@contextmanager
def _encoder_inputs(config_cls, backend="zmq_to_tokenizer", image_processor=None):
    args = ServerArgs(
        model_path="dummy",
        device="cpu",
        image_processor_backend="pil",
        encoder_transfer_backend=backend,
    )
    hf_config = config_cls(encoder_only=True, text_config={"hidden_size": 8})
    config = SimpleNamespace(
        model_path="dummy",
        hidden_size=hf_config.hidden_size,
        dtype=torch.bfloat16,
        hf_config=hf_config,
    )
    with (
        use_context(create_context(args, role="encoder")),
        patch(
            "transformers.AutoImageProcessor.from_pretrained",
            return_value=image_processor,
        ),
        patch("transformers.AutoVideoProcessor.from_pretrained", return_value=None),
        patch("transformers.AutoProcessor.from_pretrained", return_value=None),
    ):
        yield args, config


def make_preprocessor(
    request, config_cls=KimiK3Config, *, image_processor=None, media_config=None
):
    with _encoder_inputs(config_cls, image_processor=image_processor) as (args, config):
        processor = EncoderPreprocessor(
            args, config, media_config or EncoderMediaProcessorConfig()
        )
    request.addfinalizer(processor.io_executor.shutdown)
    request.addfinalizer(processor.preproc_executor.shutdown)
    return processor


@patch.dict("os.environ", SGLANG_HOST_IP="127.0.0.1")
def make_encoder(request, backend="zmq_to_tokenizer", *, config_cls=KimiK3Config):
    # Restrict model loading and distributed setup to CPU-local resources.
    model = torch.nn.Embedding.from_pretrained(torch.zeros(1, 8, dtype=torch.bfloat16))
    with (
        _encoder_inputs(config_cls, backend) as (args, config),
        patch.object(
            encoder_server.ModelConfig, "from_server_args", return_value=config
        ),
        patch.object(encoder_server, "configure_worker_media_policy", return_value=[]),
        patch.object(encoder_server, "init_distributed_environment", return_value=None),
        patch.object(encoder_server, "initialize_model_parallel", return_value=None),
        patch.object(encoder_server, "load_model", return_value=model),
        patch.object(
            encoder_server, "get_mooncake_transfer_engine", return_value=object()
        ),
        patch.object(
            encoder_server,
            "meta_registry",
            encoder_server.EncoderMetaRegistry(wait_timeout=2, sweep_timeout=2),
        ),
    ):
        encoder = MMEncoder(args)
    # Some scenarios replace the socket context after construction.
    request.addfinalizer(encoder.context.destroy)
    request.addfinalizer(encoder.sync_context.destroy)
    request.addfinalizer(encoder.executor.shutdown)
    request.addfinalizer(encoder.preprocessor.io_executor.shutdown)
    request.addfinalizer(encoder.preprocessor.preproc_executor.shutdown)

    def shutdown_lazy_executors():
        for executor in (encoder._zmq_wait_executor, encoder._gpu_forward_executor):
            if executor is not None:
                executor.shutdown()

    request.addfinalizer(shutdown_lazy_executors)
    return encoder


IMAGE_TOKEN_ID = 42


class _Tokenizer:
    def encode(self, text, allowed_special=None):
        if text.startswith("<|media_begin|>image "):
            return [10, 11]
        if text == "<|media_end|>":
            return [14]
        return []


class _HFProcessor:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.image_processor = SimpleNamespace()
        self.media_processor = SimpleNamespace(
            media_proc_cfg={
                "patch_size": 14,
                "merge_kernel_size": 2,
                "in_patch_limit": 16384,
                "patch_limit_on_one_side": 256,
                "fixed_output_tokens": None,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "transparent_bg_config": None,
            }
        )


@contextmanager
def auto_image_preprocessing():
    from sglang.srt.environ import envs
    from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor

    # Processor initialization also sets the decode policy on the class.
    with (
        envs.SGLANG_K3_IMAGE_PREPROCESS_MODE.override("auto"),
        patch.object(
            KimiK3ImageProcessor,
            "gpu_image_decode",
            KimiK3ImageProcessor.gpu_image_decode,
        ),
    ):
        yield


@contextmanager
def k3_processor(
    *,
    language_only: bool = False,
    mm_feature_transport: str = "cpu",
    mm_preprocess_cache_size_mb: int = 16,
    skip_vision_modules: bool = False,
):
    from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor

    hf_dict = {
        "model_type": "kimi_k3",
        "architectures": ["KimiK3ForConditionalGeneration"],
        "language_only": language_only,
        "skip_vision_modules": skip_vision_modules,
    }
    hf_config = SimpleNamespace(
        media_placeholder_token_id=IMAGE_TOKEN_ID,
        to_dict=lambda: dict(hf_dict),
    )
    server_args = ServerArgs(
        model_path="dummy",
        language_only=language_only,
        encoder_transfer_backend="zmq_to_tokenizer" if language_only else "auto",
        mm_feature_transport=mm_feature_transport,
        mm_process_config={},
        mm_io_worker_num=1,
        mm_processor_worker_num=0,
        tokenizer_worker_num=1,
        mm_preprocess_cache_size_mb=mm_preprocess_cache_size_mb,
    )
    with (
        use_context(create_context(server_args, role="tokenizer")),
        auto_image_preprocessing(),
    ):
        processor = KimiK3ImageProcessor(
            hf_config=hf_config,
            server_args=server_args,
            _processor=_HFProcessor(),
            transport_mode=None,
        )
        try:
            yield processor
        finally:
            processor.shutdown()
