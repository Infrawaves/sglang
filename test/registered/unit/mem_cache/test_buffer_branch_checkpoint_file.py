"""Real file persistence around buffer checkpoint placement; no model/GPU run.

CPU sentinel states stand in for model output. The query, reduced endpoint,
buffer staging, request tracker, file write and next query/read are real paths.
"""

import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache, _OngoingPrefetch
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestBufferBranchCheckpointFile(CustomTestCase):
    def test_buffer_hint_creates_a_file_checkpoint_reused_by_a_fresh_reader(self):
        config = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=8,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=True,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="buffer-branch",
            dcp_size=8,
            dcp_rank=0,
            logical_page_size=512,
            extra_config={
                "max_size": 0,
                "min_free_space": 0,
                "enable_metadata_cache": False,
            },
        )
        state = torch.tensor([[1536]], dtype=torch.int64)
        pool = SimpleNamespace(
            page_size=1,
            get_data_page=lambda i, flat=False: state[i].clone(),
            get_dummy_flat_data_page=lambda: torch.empty(1, dtype=torch.int64),
            set_from_flat_data_page=lambda i, value: state[i].copy_(value),
        )
        tokens = list(range(4000))
        keys = get_storage_hash_str(tokens, None, page_size=512)
        handle = CacheRequestHandle("branch", 0)

        def query(backend):
            controller = HybridCacheController.__new__(HybridCacheController)
            controller.storage_backend = backend
            controller.page_size = 512
            controller.storage_page_group = 1
            controller.enable_diagnostic_metrics = False
            controller._kda_l3_stats_enabled = False
            controller.prefetch_hits_sync_groups = []
            controller._all_reduce = lambda *args: None  # one simulated rank
            transfer = PoolTransfer(
                name=PoolName.MAMBA, hit_policy=PoolHitPolicy.TRAILING_PAGES
            )
            operation = PrefetchOperation(
                handle,
                tokens[1024:],
                last_hash=keys[1],
                start_page=2,
                pool_transfers=[transfer],
            )
            hashes, hit = controller._storage_hit_query(operation)
            hit = controller._sync_prefetch_hit_query(operation, hit)
            operation.hash_value = hashes[: hit // 512]
            return operation, transfer, hit

        with (
            tempfile.TemporaryDirectory() as directory,
            envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(directory),
        ):
            backend = HiCacheFile(config)
            backend.register_mem_host_pool_v2(pool, PoolName.MAMBA)
            for key in keys[:5]:
                self.assertTrue(backend.set(key, torch.tensor([1], dtype=torch.uint8)))
            checkpoint = PoolTransfer(
                name=PoolName.MAMBA,
                keys=[keys[2]],
                host_indices=torch.tensor([0]),
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
            self.assertEqual(
                backend.batch_set_v2([checkpoint]), {PoolName.MAMBA: [True]}
            )
            operation, mamba, hit = query(backend)
            self.assertEqual(hit, 512)  # state at 1536, but KV reaches 2560
            self.assertEqual(operation.query_storage_kv_end, 2560)
            mamba.keys, mamba.host_indices = (
                [operation.hash_value[-1]],
                torch.tensor([0]),
            )
            state.zero_()
            self.assertEqual(backend.batch_get_v2([mamba]), {PoolName.MAMBA: [True]})
            self.assertEqual(state.item(), 1536)

            operation.completed_tokens = hit
            operation.storage_start = 1024
            operation.host_indices = torch.arange(hit)
            operation.buffer_host_occupied_units = hit
            cache = Mock()
            cache.page_size = 512
            cache.prefetch_storage_kv_end_by_reqid = {}
            cache.prefetch_loaded_tokens_by_reqid = {}
            cache.prefetch_loaded_storage_start_by_reqid = {}
            cache.ongoing_prefetch = {
                handle: _OngoingPrefetch(
                    0,
                    RadixKey(array("q", tokens[1024:1536])),
                    operation.host_indices,
                    operation,
                    None,
                    {ComponentType.MAMBA: [mamba]},
                )
            }
            pipeline = BufferModePipeline.__new__(BufferModePipeline)
            pipeline._cache = cache
            pipeline.reset()
            pipeline.set_prefix_ctx(handle, tokens[:1024])
            pipeline.stage_completed_prefetch(handle, hit, operation.hash_value)
            held = pipeline.staged_prefetches[handle]

            with get_context().override_server_args(
                model_path="dummy",
                page_size=64,
                _mamba_cache_chunk_size=64,
            ):
                sampling = SamplingParams(max_new_tokens=1)
                sampling.normalize(None)
                req = Req("branch", "", array("q", tokens), sampling, vocab_size=4096)
                req.prefix_len = held.matched_len + held.num_tokens
                req.extend_end = len(tokens)
                req.storage_kv_end_hint = UnifiedRadixCache.pop_prefetch_storage_kv_end(
                    cache, handle
                )
                tree = SimpleNamespace(page_size=512, supports_mamba=lambda: True)
                with patch(
                    "sglang.srt.managers.schedule_batch.match_kv_cache",
                    return_value=SimpleNamespace(
                        mamba_branching_seqlen=None, cache_protected_len=None
                    ),
                ):
                    req.init_next_round_input(tree)
                batch = ScheduleBatch(reqs=[req])
                batch.tree_cache = tree
                batch.model_config = SimpleNamespace(
                    hf_text_config=SimpleNamespace(mamba_chunk_size=64)
                )
                batch.token_to_kv_pool_allocator = SimpleNamespace(storage=None)
                batch.req_to_token_pool = Mock()
                batch.req_to_token_pool.get_mamba_ping_pong_other_idx.return_value = 1
                req.kv.mamba_next_track_idx = 0
                with patch(
                    "sglang.srt.managers.schedule_batch.get_parallel",
                    return_value=SimpleNamespace(dcp_enabled=True),
                ):
                    entry = batch._mamba_radix_cache_v2_req_prepare_for_extend(req)
                depth = req.kv.mamba_last_track_seqlen
                self.assertEqual((depth, entry.track_seqlen), (2560, 2561))

            # Simulated model output is keyed by the real tracker's depth.
            state.fill_(depth)
            checkpoint.keys = [keys[depth // 512 - 1]]
            self.assertEqual(
                backend.batch_set_v2([checkpoint]), {PoolName.MAMBA: [True]}
            )
            reader = HiCacheFile(config)
            reader.register_mem_host_pool_v2(pool, PoolName.MAMBA)
            fresh, restored, fresh_hit = query(reader)
            self.assertEqual(1024 + fresh_hit, depth)
            restored.keys, restored.host_indices = (
                [fresh.hash_value[-1]],
                torch.tensor([0]),
            )
            state.zero_()
            self.assertEqual(reader.batch_get_v2([restored]), {PoolName.MAMBA: [True]})
            self.assertEqual(state.item(), depth)


if __name__ == "__main__":
    unittest.main()
