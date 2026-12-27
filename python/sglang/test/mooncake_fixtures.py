"""Load the real Mooncake adapter against an in-process client."""

from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
from sglang.srt.mem_cache.storage.mooncake_store import mooncake_store
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeStoreConfig,
)


def mooncake_bindings(client_cls, replicate_cls=SimpleNamespace):
    bindings = ModuleType("mooncake.store")
    bindings.MooncakeDistributedStore = client_cls
    bindings.ReplicateConfig = replicate_cls
    return patch.dict(
        "sys.modules", {"mooncake": ModuleType("mooncake"), "mooncake.store": bindings}
    )


def make_mooncake_store(client_cls, extra=None):
    config = MooncakeStoreConfig(
        local_hostname="localhost",
        metadata_server="P2PHANDSHAKE",
        global_segment_size=0,
        local_buffer_size=0,
        protocol="tcp",
        device_name="",
        master_server_address="localhost:50051",
        master_metrics_port=9003,
        check_server=False,
        standalone_storage=False,
        client_server_address="",
    )
    storage_config = HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=True,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=None,
        extra_config=extra,
    )
    with (
        mooncake_bindings(client_cls),
        patch.object(mooncake_store, "load_mooncake_store_config", return_value=config),
    ):
        return mooncake_store.MooncakeStore(storage_config)
