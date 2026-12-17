"""Unit tests for Kimi-K3 decoupled Dense DWDP layout planning and scope parsing."""

from contextlib import nullcontext
import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.communication.k3_dense_weight_stream import (
    ALL_DENSE_DWDP_SCOPES,
    DEFAULT_WEIGHT_ALIGNMENT,
    STAGE_ATTN,
    STAGE_SHARED,
    DenseWeightSpec,
    DenseWeightStream,
    build_dense_layout_plan,
    parse_dense_dwdp_scopes,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _simulate_reconstruct(weights_by_key, specs, world_size):
    """Simulate rank-0..W-1 pool packing and 1D pull copies on CPU byte buffers."""
    plans = [
        build_dense_layout_plan(specs, rank=r, world_size=world_size)
        for r in range(world_size)
    ]
    # All ranks must agree on pool size, staging sizes, and offsets.
    base = plans[0]
    for p in plans[1:]:
        assert p.pool_bytes == base.pool_bytes
        assert p.stage_staging_bytes == base.stage_staging_bytes
        assert p.pool_offsets == base.pool_offsets
        assert p.staging_offsets == base.staging_offsets

    # Build each rank's local pool byte buffer.
    pools = [torch.zeros(base.pool_bytes, dtype=torch.uint8) for _ in range(world_size)]
    for spec in specs:
        key = (spec.layer_idx, spec.stage, spec.name)
        full_t = weights_by_key[key]
        shard_rows = spec.rows // world_size
        shard_bytes = spec.nbytes // world_size
        p_off = base.pool_offsets[key]
        for r in range(world_size):
            shard_t = full_t[r * shard_rows : (r + 1) * shard_rows].contiguous()
            pools[r][p_off : p_off + shard_bytes] = shard_t.view(torch.uint8).reshape(-1)

    return plans, pools


class TestDenseDwdpScopeParsing(CustomTestCase):
    def test_valid_scopes(self):
        cases = {
            None: frozenset(),
            "": frozenset(),
            "off": frozenset(),
            "OFF": frozenset(),
            "0": frozenset(),
            "false": frozenset(),
            "none": frozenset(),
            "attn": frozenset({STAGE_ATTN}),
            "ATTN": frozenset({STAGE_ATTN}),
            "shared": frozenset({STAGE_SHARED}),
            "all": ALL_DENSE_DWDP_SCOPES,
            "1": ALL_DENSE_DWDP_SCOPES,
            "true": ALL_DENSE_DWDP_SCOPES,
            "attn,shared": ALL_DENSE_DWDP_SCOPES,
            "shared, attn": ALL_DENSE_DWDP_SCOPES,
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(parse_dense_dwdp_scopes(raw), expected)

    def test_invalid_scope_raises(self):
        for bad in ("moe", "attn,routed", "unknown"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_dense_dwdp_scopes(bad)


class TestDenseWeightStreamPlan(CustomTestCase):
    def _sample_model_weights(self):
        # Mix of Layer 0 (KDA dense-only), Layer 1 (KDA + MoE shared), Layer 2 (MLA + MoE shared).
        attn_weights = {
            (0, STAGE_ATTN, "fused_qkvg_proj"): torch.randn(64, 16, dtype=torch.bfloat16),
            (0, STAGE_ATTN, "o_proj"): torch.randn(16, 16, dtype=torch.bfloat16),
            (1, STAGE_ATTN, "fused_qkvg_proj"): torch.randn(64, 16, dtype=torch.bfloat16),
            (1, STAGE_ATTN, "o_proj"): torch.randn(16, 16, dtype=torch.bfloat16),
            (2, STAGE_ATTN, "fused_qkv_a_proj_with_mqa"): torch.randn(
                32, 16, dtype=torch.bfloat16
            ),
            (2, STAGE_ATTN, "q_b_proj"): torch.randn(32, 8, dtype=torch.bfloat16),
            (2, STAGE_ATTN, "g_proj"): torch.randn(32, 16, dtype=torch.bfloat16),
            (2, STAGE_ATTN, "o_proj"): torch.randn(16, 32, dtype=torch.bfloat16),
        }
        shared_weights = {
            (1, STAGE_SHARED, "shared_gate_up_proj"): torch.randn(
                48, 16, dtype=torch.bfloat16
            ),
            (1, STAGE_SHARED, "shared_down_proj"): torch.randn(
                16, 24, dtype=torch.bfloat16
            ),
            (2, STAGE_SHARED, "shared_gate_up_proj"): torch.randn(
                48, 16, dtype=torch.bfloat16
            ),
            (2, STAGE_SHARED, "shared_down_proj"): torch.randn(
                16, 24, dtype=torch.bfloat16
            ),
        }
        return attn_weights, shared_weights

    def _make_specs(self, weights):
        return [
            DenseWeightSpec(
                layer_idx=li,
                stage=st,
                name=nm,
                rows=t.shape[0],
                cols=t.shape[1],
                elem_size=t.element_size(),
            )
            for (li, st, nm), t in weights.items()
        ]

    def test_attn_only_shared_only_and_combined_all(self):
        attn_w, shared_w = self._sample_model_weights()
        combined_w = {**attn_w, **shared_w}

        for mode, weights, expected_stages in (
            ("attn", attn_w, {STAGE_ATTN}),
            ("shared", shared_w, {STAGE_SHARED}),
            ("all", combined_w, {STAGE_ATTN, STAGE_SHARED}),
        ):
            specs = self._make_specs(weights)
            for world in (2, 4, 8, 16):
                with self.subTest(mode=mode, world=world):
                    plans, pools = _simulate_reconstruct(weights, specs, world)
                    base = plans[0]
                    self.assertEqual(set(base.stage_staging_bytes.keys()), expected_stages)

                    # Every pool and staging offset must respect 256-byte alignment.
                    for off in base.pool_offsets.values():
                        self.assertEqual(off % DEFAULT_WEIGHT_ALIGNMENT, 0)
                    for off in base.staging_offsets.values():
                        self.assertEqual(off % DEFAULT_WEIGHT_ALIGNMENT, 0)

                    # Every destination rank reconstructs every layer/stage bit-identically.
                    for rank in range(world):
                        plan = plans[rank]
                        for (stage, layer_idx), ops in plan.copy_plans.items():
                            # Peers first, local rank last.
                            layer_specs = [
                                s
                                for s in specs
                                if s.stage == stage and s.layer_idx == layer_idx
                            ]
                            k = len(layer_specs)
                            self.assertEqual(len(ops), k * world)
                            sources = [op.src_rank for op in ops]
                            self.assertEqual(sources[-k:], [rank] * k)
                            self.assertNotIn(rank, sources[:-k])

                            staging = torch.zeros(
                                plan.stage_staging_bytes[stage], dtype=torch.uint8
                            )
                            for op in ops:
                                staging[op.dst_offset : op.dst_offset + op.nbytes] = (
                                    pools[op.src_rank][
                                        op.src_offset : op.src_offset + op.nbytes
                                    ]
                                )
                            for s in layer_specs:
                                key = (s.layer_idx, s.stage, s.name)
                                s_off = plan.staging_offsets[key]
                                rebuilt = (
                                    staging[s_off : s_off + s.nbytes]
                                    .view(torch.bfloat16)
                                    .view(s.rows, s.cols)
                                )
                                torch.testing.assert_close(rebuilt, weights[key])

    def test_combined_pool_packs_both_stages_into_single_pool(self):
        attn_w, shared_w = self._sample_model_weights()
        attn_plan = build_dense_layout_plan(
            self._make_specs(attn_w), rank=0, world_size=8
        )
        shared_plan = build_dense_layout_plan(
            self._make_specs(shared_w), rank=0, world_size=8
        )
        all_plan = build_dense_layout_plan(
            self._make_specs({**attn_w, **shared_w}), rank=0, world_size=8
        )
        # Single pool bytes equal the sum of the two aligned sub-pools.
        self.assertEqual(
            all_plan.pool_bytes, attn_plan.pool_bytes + shared_plan.pool_bytes
        )
        # Ping-pong slot indices per stage are dense 0..N-1 in forward order.
        self.assertEqual(all_plan.stage_layer_slots[STAGE_ATTN], {0: 0, 1: 1, 2: 2})
        self.assertEqual(all_plan.stage_layer_slots[STAGE_SHARED], {1: 0, 2: 1})

    def test_validation_errors(self):
        bad_rows = [DenseWeightSpec(0, STAGE_ATTN, "o_proj", rows=10, cols=8, elem_size=2)]
        with self.assertRaises(ValueError):
            build_dense_layout_plan(bad_rows, rank=0, world_size=4)

        dup = [
            DenseWeightSpec(0, STAGE_ATTN, "o_proj", rows=16, cols=8, elem_size=2),
            DenseWeightSpec(0, STAGE_ATTN, "o_proj", rows=16, cols=8, elem_size=2),
        ]
        with self.assertRaises(ValueError):
            build_dense_layout_plan(dup, rank=0, world_size=4)


class _FakeEvent:
    def __init__(self, name: str, log: list):
        self.name = name
        self.log = log

    def record(self, stream):
        self.log.append(("record", self.name, stream.name))


class _FakeStream:
    def __init__(self, name: str, log: list):
        self.name = name
        self.log = log

    def wait_stream(self, other):
        self.log.append(("wait_stream", self.name, other.name))

    def wait_event(self, event):
        self.log.append(("wait_event", self.name, event.name))


class _FakeGraph:
    def __init__(self, key, log: list):
        self.key = key
        self.log = log

    def replay(self):
        self.log.append(("replay", self.key))


class TestDenseWeightStreamStateMachine(CustomTestCase):
    def _make_stream(self, *, with_graphs: bool = True):
        log: list = []
        current = _FakeStream("main", log)
        copy = _FakeStream("copy", log)

        stream = DenseWeightStream.__new__(DenseWeightStream)
        stream._finalized = True
        stream._active_stages = frozenset({STAGE_ATTN, STAGE_SHARED})
        stream._stage_layer_slots = {
            STAGE_ATTN: {0: 0, 1: 1, 2: 2},
            STAGE_SHARED: {1: 0, 2: 1},
        }
        stream._copy_stream = copy
        stream._raw_plans = {
            (STAGE_ATTN, li): [("raw", STAGE_ATTN, li)] for li in (0, 1, 2)
        }
        stream._raw_plans.update(
            {(STAGE_SHARED, li): [("raw", STAGE_SHARED, li)] for li in (1, 2)}
        )
        stream._graphs = (
            {k: _FakeGraph(k, log) for k in stream._raw_plans}
            if with_graphs
            else None
        )
        stream._fork_event = _FakeEvent("fork", log)
        stream._ready_events = {
            st: [_FakeEvent(f"ready:{st}:0", log), _FakeEvent(f"ready:{st}:1", log)]
            for st in stream._active_stages
        }
        stream._consumed_events = {
            st: [
                _FakeEvent(f"consumed:{st}:0", log),
                _FakeEvent(f"consumed:{st}:1", log),
            ]
            for st in stream._active_stages
        }
        stream._has_consumed = {st: [False, False] for st in stream._active_stages}
        stream._pending_layer = {st: [None, None] for st in stream._active_stages}
        stream._pending_replayed = {st: [False, False] for st in stream._active_stages}
        stream._launch_raw = lambda plan: log.append(("launch_raw", plan))
        return stream, current, log

    def test_eager_copy_graph_prefetch_acquire_release_and_war(self):
        stream, current, log = self._make_stream(with_graphs=True)
        stream._is_capturing = lambda s: False

        with (
            mock.patch("torch.cuda.current_stream", return_value=current),
            mock.patch("torch.cuda.stream", side_effect=lambda s: nullcontext()),
        ):
            stream.prefetch_attn(0)
            # Idempotent duplicate prefetch is a no-op.
            stream.prefetch_attn(0)
            stream.acquire_attn(0)
            stream.release_attn(0)
            # Layer 2 aliases slot 0 -> buf 0, so it must wait on consumed:attn:0.
            stream.prefetch_attn(2)
            stream.acquire_attn(2)

        self.assertEqual(
            log,
            [
                ("record", "fork", "main"),
                ("wait_event", "copy", "fork"),
                ("replay", (STAGE_ATTN, 0)),
                ("record", "ready:attn:0", "copy"),
                ("wait_event", "main", "ready:attn:0"),
                ("record", "consumed:attn:0", "main"),
                ("record", "fork", "main"),
                ("wait_event", "copy", "fork"),
                ("wait_event", "copy", "consumed:attn:0"),
                ("replay", (STAGE_ATTN, 2)),
                ("record", "ready:attn:0", "copy"),
                ("wait_event", "main", "ready:attn:0"),
            ],
        )

    def test_capture_skips_cross_segment_prefetch_and_stages_in_acquire(self):
        stream, current, log = self._make_stream(with_graphs=True)
        stream._has_consumed[STAGE_SHARED][0] = True
        stream._is_capturing = lambda s: True

        with mock.patch("torch.cuda.current_stream", return_value=current):
            stream.prefetch_shared(1)
            self.assertEqual(log, [])
            self.assertIsNone(stream._pending_layer[STAGE_SHARED][0])

            stream.acquire_shared(1)
            stream.release_shared(1)

        self.assertEqual(
            log,
            [
                ("wait_stream", "copy", "main"),
                ("launch_raw", [("raw", STAGE_SHARED, 1)]),
                ("wait_stream", "main", "copy"),
            ],
        )
        self.assertFalse(stream._has_consumed[STAGE_SHARED][0])

    def test_eager_prefetch_then_captured_acquire_avoids_external_event_wait(self):
        stream, current, log = self._make_stream(with_graphs=True)
        capturing = [False]
        stream._is_capturing = lambda s: capturing[0]

        with (
            mock.patch("torch.cuda.current_stream", return_value=current),
            mock.patch("torch.cuda.stream", side_effect=lambda s: nullcontext()),
        ):
            stream.prefetch_attn(0)
            self.assertTrue(stream._pending_replayed[STAGE_ATTN][0])
            log.clear()

            # Switch into CUDA graph capture before acquire_attn(0).
            capturing[0] = True
            stream.acquire_attn(0)

        # Must stage in-segment via wait_stream and never wait on eager ready event.
        self.assertEqual(
            log,
            [
                ("wait_stream", "copy", "main"),
                ("launch_raw", [("raw", STAGE_ATTN, 0)]),
                ("wait_stream", "main", "copy"),
            ],
        )
        self.assertIsNone(stream._pending_layer[STAGE_ATTN][0])
        self.assertFalse(stream._pending_replayed[STAGE_ATTN][0])

    def test_raw_fallback_without_copy_graphs(self):
        stream, current, log = self._make_stream(with_graphs=False)
        stream._is_capturing = lambda s: False

        with mock.patch("torch.cuda.current_stream", return_value=current):
            stream.prefetch_attn(1)
            stream.acquire_attn(1)
            stream.release_attn(1)

        self.assertEqual(
            log,
            [
                ("wait_stream", "copy", "main"),
                ("launch_raw", [("raw", STAGE_ATTN, 1)]),
                ("wait_stream", "main", "copy"),
            ],
        )


class TestDenseWeightStreamLoadTimeSharding(CustomTestCase):
    def _make_cpu_stream(self, entries, *, rank: int, world_size: int):
        specs = [
            DenseWeightSpec(
                layer_idx=li,
                stage=st,
                name=name,
                rows=shape[0],
                cols=shape[1],
                elem_size=torch.empty((), dtype=dtype).element_size(),
            )
            for li, st, name, _mod, shape, dtype in entries
        ]
        plan = build_dense_layout_plan(specs, rank=rank, world_size=world_size)
        pool = torch.zeros(plan.pool_bytes, dtype=torch.uint8)

        stream = DenseWeightStream.__new__(DenseWeightStream)
        stream._rank = rank
        stream._world_size = world_size
        stream._plan = plan
        stream._spec_by_key = {(s.layer_idx, s.stage, s.name): s for s in specs}
        stream._loaded_ranges = {k: [] for k in stream._spec_by_key}
        stream._finalized = False
        stream._pool_slices = {}
        for li, st, name, mod, _shape, dtype in entries:
            key = (li, st, name)
            spec = stream._spec_by_key[key]
            shard_rows = spec.rows // world_size
            shard_bytes = spec.nbytes // world_size
            p_off = plan.pool_offsets[key]
            stream._pool_slices[key] = (
                pool[p_off : p_off + shard_bytes]
                .view(dtype)
                .view(shard_rows, spec.cols)
            )
            stream._install_weight_loader(key, mod)
        return stream, pool, plan

    def test_load_time_sharding_stacked_straddling_and_plain(self):
        # Exercises:
        #   - MergedColumnParallelLinear 4-block fused_qkvg_proj (shard_id 0..3)
        #   - Straddling ReplicatedLinear fused_qkv_a_proj_with_mqa (24 + 8 = 32
        #     rows, or realistic 1536 + 576 = 2112 scaled down: 24 + 8 vs 21 + 11)
        #     where a rank's shard crosses the q_a / kv_a boundary
        #   - QKVParallelLinear ("q", "k", "v")
        #   - MergedColumnParallelLinear 2-block shared gate_up_proj (shard_id 0, 1)
        #   - Plain RowParallelLinear shared down_proj (shard_id=None)
        for world in (2, 4, 8):
            with self.subTest(world=world):
                torch.manual_seed(100 + world)
                cols = 16
                qkvg_blocks = [torch.randn(16, cols, dtype=torch.bfloat16) for _ in range(4)]
                qkvg_full = torch.cat(qkvg_blocks, dim=0)  # 64 rows

                # 21 + 11 = 32 rows (divisible by 8, boundary 21 is NOT a multiple of 4/8/16!)
                q_a = torch.randn(21, cols, dtype=torch.bfloat16)
                kv_a = torch.randn(11, cols, dtype=torch.bfloat16)
                qkv_a_full = torch.cat([q_a, kv_a], dim=0)

                q_u = torch.randn(16, cols, dtype=torch.bfloat16)
                k_u = torch.randn(8, cols, dtype=torch.bfloat16)
                v_u = torch.randn(8, cols, dtype=torch.bfloat16)
                qkv_unfused_full = torch.cat([q_u, k_u, v_u], dim=0)  # 32 rows

                gate = torch.randn(16, cols, dtype=torch.bfloat16)
                up = torch.randn(16, cols, dtype=torch.bfloat16)
                gate_up_full = torch.cat([gate, up], dim=0)  # 32 rows

                down_full = torch.randn(16, cols, dtype=torch.bfloat16)

                pools = []
                plans = []
                for rank in range(world):
                    m_qkvg = types.SimpleNamespace(
                        weight=torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16)),
                        output_sizes=[16, 16, 16, 16],
                    )
                    m_qkv_a = types.SimpleNamespace(
                        weight=torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16)),
                    )
                    m_qkv_u = types.SimpleNamespace(
                        weight=torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16)),
                        num_heads=4,
                        num_kv_heads=2,
                        head_size=4,
                        v_head_size=4,
                    )
                    m_gu = types.SimpleNamespace(
                        weight=torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16)),
                        output_sizes=[16, 16],
                    )
                    m_down = types.SimpleNamespace(
                        weight=torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16)),
                    )
                    entries = [
                        (0, STAGE_ATTN, "fused_qkvg_proj", m_qkvg, (64, cols), torch.bfloat16),
                        (1, STAGE_ATTN, "fused_qkv_a_proj_with_mqa", m_qkv_a, (32, cols), torch.bfloat16),
                        (2, STAGE_ATTN, "qkv_proj", m_qkv_u, (32, cols), torch.bfloat16),
                        (1, STAGE_SHARED, "shared_gate_up_proj", m_gu, (32, cols), torch.bfloat16),
                        (1, STAGE_SHARED, "shared_down_proj", m_down, (16, cols), torch.bfloat16),
                    ]
                    stream, pool, plan = self._make_cpu_stream(
                        entries, rank=rank, world_size=world
                    )
                    for sid, blk in enumerate(qkvg_blocks):
                        m_qkvg.weight.weight_loader(m_qkvg.weight, blk, sid)
                    m_qkv_a.weight._dense_dwdp_load_rows(q_a, row_offset=0)
                    m_qkv_a.weight._dense_dwdp_load_rows(kv_a, row_offset=21)
                    m_qkv_u.weight.weight_loader(m_qkv_u.weight, q_u, "q")
                    m_qkv_u.weight.weight_loader(m_qkv_u.weight, k_u, "k")
                    m_qkv_u.weight.weight_loader(m_qkv_u.weight, v_u, "v")
                    m_gu.weight.weight_loader(m_gu.weight, gate, 0)
                    m_gu.weight.weight_loader(m_gu.weight, up, 1)
                    m_down.weight.weight_loader(m_down.weight, down_full)

                    stream.check_loaded()
                    pools.append(pool)
                    plans.append(plan)

                expected = {
                    (0, STAGE_ATTN, "fused_qkvg_proj"): qkvg_full,
                    (1, STAGE_ATTN, "fused_qkv_a_proj_with_mqa"): qkv_a_full,
                    (2, STAGE_ATTN, "qkv_proj"): qkv_unfused_full,
                    (1, STAGE_SHARED, "shared_gate_up_proj"): gate_up_full,
                    (1, STAGE_SHARED, "shared_down_proj"): down_full,
                }
                for rank in range(world):
                    plan = plans[rank]
                    for (stage, layer_idx), ops in plan.copy_plans.items():
                        staging = torch.zeros(
                            plan.stage_staging_bytes[stage], dtype=torch.uint8
                        )
                        for op in ops:
                            staging[op.dst_offset : op.dst_offset + op.nbytes] = (
                                pools[op.src_rank][
                                    op.src_offset : op.src_offset + op.nbytes
                                ]
                            )
                        for key, ref in expected.items():
                            if key[0] == layer_idx and key[1] == stage:
                                s_off = plan.staging_offsets[key]
                                nbytes = ref.numel() * ref.element_size()
                                rebuilt = (
                                    staging[s_off : s_off + nbytes]
                                    .view(ref.dtype)
                                    .view(ref.shape)
                                )
                                torch.testing.assert_close(rebuilt, ref)

    def test_load_time_error_guards(self):
        m = types.SimpleNamespace(
            weight=torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16)),
            output_sizes=[8, 8],
        )
        entries = [(0, STAGE_SHARED, "shared_gate_up_proj", m, (16, 8), torch.bfloat16)]
        stream, _, _ = self._make_cpu_stream(entries, rank=0, world_size=2)

        # Incomplete load fails check_loaded.
        with self.assertRaises(RuntimeError):
            stream.check_loaded()

        blk = torch.randn(8, 8, dtype=torch.bfloat16)
        m.weight.weight_loader(m.weight, blk, 0)
        stream.check_loaded()

        # Duplicate load of the same rows fails fast.
        with self.assertRaises(RuntimeError):
            m.weight.weight_loader(m.weight, blk, 0)

        # Post-finalization load fails fast.
        stream._finalized = True
        with self.assertRaises(RuntimeError):
            m.weight.weight_loader(m.weight, blk, 1)

        # Mismatched shard_offsets sum vs spec.rows fails fast at install time.
        bad_merged = types.SimpleNamespace(
            weight=torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16)),
            output_sizes=[8, 6],
        )
        with self.assertRaises(ValueError):
            self._make_cpu_stream(
                [(0, STAGE_SHARED, "shared_gate_up_proj", bad_merged, (16, 8), torch.bfloat16)],
                rank=0,
                world_size=2,
            )
        bad_qkv = types.SimpleNamespace(
            weight=torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16)),
            num_heads=4,
            num_kv_heads=2,
            head_size=4,
            v_head_size=2,
        )
        with self.assertRaises(ValueError):
            self._make_cpu_stream(
                [(0, STAGE_ATTN, "qkv_proj", bad_qkv, (32, 8), torch.bfloat16)],
                rank=0,
                world_size=2,
            )


if __name__ == "__main__":
    unittest.main()
