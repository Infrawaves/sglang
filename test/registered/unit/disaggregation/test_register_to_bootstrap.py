"""Unit tests for srt/disaggregation/common/conn — register_to_bootstrap retry logic."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.test_utils import CustomTestCase


class TestRegisterToBootstrap(CustomTestCase):
    """Tests for CommonKVManager.register_to_bootstrap retry/backoff behavior."""

    def setUp(self):
        # register_to_bootstrap reads get_parallel().load_balance_method /
        # .enable_dsa_cache_layer_split and get_serving().port from the
        # published config.
        override = get_context().override_server_args(
            load_balance_method="follow_bootstrap_room", port=30000
        )
        override.install()
        self.addCleanup(override.restore)

    @patch("sglang.srt.disaggregation.common.conn.time")
    @patch("sglang.srt.disaggregation.common.conn.requests.put")
    def test_payload_contains_required_fields(self, mock_put, mock_time):
        mock_time.monotonic.return_value = 0.0
        success_resp = MagicMock()
        success_resp.status_code = 200
        mock_put.return_value = success_resp

        mgr = self._make_manager()
        mgr.register_to_bootstrap()

        call_kwargs = mock_put.call_args
        payload = call_kwargs[1]["json"]
        required_fields = [
            "attn_tp_size",
            "attn_tp_rank",
            "attn_cp_size",
            "attn_cp_rank",
            "attn_dp_size",
            "attn_dp_rank",
            "pp_size",
            "pp_rank",
            "system_dp_size",
            "system_dp_rank",
            "rank_ip",
            "rank_port",
            "page_size",
            "kv_cache_dtype",
            # Decode pulls from every shard-group rank when this is set.
            "enable_kv_cache_sharding",
            # Self-registered HTTP API port used to derive the PD retract
            # rebootstrap /generate URL on the decode side.
            "prefill_http_port",
        ]
        for field in required_fields:
            self.assertIn(field, payload)
        self.assertEqual(payload["prefill_http_port"], 30000)

    @patch("sglang.srt.disaggregation.common.conn.requests.put")
    def test_rust_attention_dp_replicates_complete_topology_across_hosts(
        self, mock_put
    ):
        mock_world_group = MagicMock()
        success_resp = MagicMock()
        success_resp.status_code = 200
        mock_put.return_value = success_resp

        schedulers = (
            (0, 0, "10.0.0.1", 17000, 8765),
            (0, 1, "10.0.0.1", 17001, None),
            (1, 0, "10.0.0.2", 17002, 8766),
            (1, 1, "10.0.0.2", 17003, None),
        )

        def gather_topology(payload):
            return [
                {
                    **payload,
                    "attn_dp_rank": dp_rank,
                    "attn_tp_rank": tp_rank,
                    "rank_ip": host,
                    "rank_port": rank_port,
                }
                for dp_rank, tp_rank, host, rank_port, _ in schedulers
            ]

        mock_world_group.all_gather_object.side_effect = gather_topology

        with (
            get_parallel().override(world_group=mock_world_group),
            envs.SGLANG_RUST_SERVER.override(True),
        ):
            for dp_rank, tp_rank, local_ip, _, rust_http_port in schedulers:
                manager = self._make_manager()
                manager.attn_dp_size = 2
                manager.attn_dp_rank = dp_rank
                manager.attn_tp_size = 2
                manager.attn_tp_rank = tp_rank
                manager.local_ip = local_ip
                manager.bootstrap_host = local_ip
                manager.kv_args.rust_http_port = rust_http_port
                manager.register_to_bootstrap()

        topology_by_registry = {}
        for put_call in mock_put.call_args_list:
            payload = put_call.kwargs["json"]
            topology_by_registry.setdefault(put_call.args[0], {})[
                (payload["attn_dp_rank"], payload["attn_tp_rank"])
            ] = (payload["rank_ip"], payload["rank_port"])
        complete_topology = {
            (dp, tp): (host, rank_port) for dp, tp, host, rank_port, _ in schedulers
        }
        self.assertEqual(
            topology_by_registry,
            {
                "http://10.0.0.1:8765/route": complete_topology,
                "http://10.0.0.2:8766/route": complete_topology,
            },
        )
        self.assertEqual(mock_put.call_count, 8)
        self.assertEqual(
            {
                (put_call.args[0], put_call.kwargs["json"]["prefill_http_port"])
                for put_call in mock_put.call_args_list
            },
            {
                ("http://10.0.0.1:8765/route", 8765),
                ("http://10.0.0.2:8766/route", 8766),
            },
        )
        self.assertEqual(
            [
                (
                    gather_call.args[0]["attn_dp_rank"],
                    gather_call.args[0]["attn_tp_rank"],
                )
                for gather_call in mock_world_group.all_gather_object.call_args_list
            ],
            [(dp, tp) for dp, tp, _, _, _ in schedulers],
        )

    @patch("sglang.srt.disaggregation.common.conn.time")
    @patch("sglang.srt.disaggregation.common.conn.requests.put")
    def test_wildcard_host_0000_uses_ipv4_loopback(self, mock_put, mock_time):
        """When --host 0.0.0.0 is used, the PUT must target IPv4 loopback.

        Scenario: cross-node P/D disagg where each role runs on a single node
        (tp=1).  Each machine runs its own SGLang instance with --host 0.0.0.0
        to accept remote connections.  dist_init_addr is None because tp=1
        needs no multi-node rendezvous, so register_to_bootstrap takes the
        else-branch and would use bootstrap_host="0.0.0.0" as the PUT target.
        aiohttp >=3.9 rejects that with HTTP 403 because 0.0.0.0 is not a
        valid Host header value.

        Fix: substitute same-family loopback when bootstrap_host is a wildcard.
        """
        mock_time.monotonic.return_value = 0.0
        success_resp = MagicMock()
        success_resp.status_code = 200
        mock_put.return_value = success_resp

        mgr = self._make_manager()
        mgr.bootstrap_host = "0.0.0.0"
        mgr.local_ip = "192.168.1.10"
        mgr.register_to_bootstrap()

        url_used = mock_put.call_args[0][0]
        self.assertNotIn("0.0.0.0", url_used)
        self.assertIn("127.0.0.1", url_used)

    @contextmanager
    def _mooncake_startup(self, events, *, staging=False, real_receiver=False):
        from sglang.srt.disaggregation.common import conn as common
        from sglang.srt.disaggregation.mooncake import conn as mooncake

        args = SimpleNamespace(
            gpu_id=0,
            kv_data_ptrs=[10],
            kv_data_lens=[4096],
            kv_item_lens=[16],
            aux_data_ptrs=[20],
            aux_data_lens=[128],
            state_data_ptrs=[],
            state_data_lens=[],
            state_item_lens=[],
            state_types=[],
            kv_cache_dtype_str="auto",
            kv_layout=None,
            system_dp_rank=0,
            engine_rank=0,
            pp_rank=0,
            num_draft_entries=0,
            page_size=16,
        )
        mgr = mooncake.MooncakeKVManager
        with (
            get_parallel().override(
                attn_tp_rank=0,
                attn_cp_rank=0,
                attn_dcp_rank=0,
                attn_dp_rank=0,
                pp_group=None,
            ),
            envs.SGLANG_DISAGGREGATION_QUEUE_SIZE.override(4 if staging else 0),
            envs.SGLANG_ENABLE_FAILED_SESSION_PROBE.override(False),
            envs.SGLANG_DISAGG_STAGING_BUFFER.override(staging),
            envs.SGLANG_K31_SEED_PP2.override(False),
            envs.SGLANG_K31_DUMMY_PP2.override(False),
            nullcontext()
            if staging or real_receiver
            else patch.object(common.zmq, "Context"),
            patch.object(common, "get_local_ip_auto", return_value="127.0.0.1"),
            patch.object(
                common,
                "get_zmq_socket_on_host",
                side_effect=lambda ctx, kind, host: (4321, ctx.socket(kind)),
            ),
            patch.object(mooncake, "get_mooncake_transfer_engine") as get_engine,
            # Use an idle real receiver to exercise teardown after route failure.
            nullcontext()
            if staging or real_receiver
            else patch.object(
                mgr,
                "start_prefill_thread",
                side_effect=lambda: events.append("receive"),
            ),
            patch.object(common.requests, "put") as put,
        ):
            yield args, mgr, get_engine, put

    def test_mooncake_route_requires_registered_buffers(self):
        """A failed GPU/metadata handoff must not advertise an unusable endpoint."""
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.disaggregation.mooncake.preregister import preregister

        events = []
        with self._mooncake_startup(events) as (args, mgr, get_engine, put):

            def publish(*args, **kwargs):
                events.append("publish")
                return SimpleNamespace(status_code=200)

            put.side_effect = publish
            for early, results in [
                (False, [-1]),
                (True, [-1]),
                (True, [0, -1]),
                (True, [0, 0]),
                (False, [0]),
            ]:
                with self.subTest(early=early, results=results):
                    events.clear()
                    engine = MagicMock(pd_registration_failed=False)
                    get_engine.return_value = engine
                    engine.batch_deregister.return_value = 0
                    codes = iter(results)

                    def register(ptrs, sizes):
                        events.append(tuple(ptrs))
                        return next(codes)

                    engine.batch_register.side_effect = register
                    scope = (
                        preregister(engine, args, 0, lambda _: None)
                        if early
                        else nullcontext()
                    )
                    failed = results[-1] != 0
                    outcome = (
                        self.assertRaisesRegex(RuntimeError, "registration failed")
                        if failed
                        else nullcontext()
                    )
                    with outcome, scope as pending:
                        manager = mgr(
                            args,
                            DisaggregationMode.PREFILL,
                            None,
                            preregistration=pending,
                        )
                        manager.teardown()
                    batches = [(10,), (20,)] if early else [(10, 20)]
                    self.assertEqual(
                        events,
                        batches[: len(results)]
                        + ([] if failed else ["receive", "publish"]),
                    )

    def test_kv_deregistration_failure_blocks_pause_and_reuse(self):
        from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.scheduler_components.weight_updater import (
            SchedulerWeightUpdaterManager,
        )

        with self._mooncake_startup([]) as (args, mgr, get_engine, put):
            put.return_value.status_code = 200
            for failure in (-1, OSError("transport failed")):
                with self.subTest(failure=failure):
                    engine = MagicMock(pd_registration_failed=False)
                    engine.batch_register.return_value = 0
                    engine.batch_deregister.side_effect = [failure]
                    get_engine.return_value = engine
                    manager = mgr(args, DisaggregationMode.PREFILL, None)
                    scheduler = SimpleNamespace(
                        _engine_paused=False,
                        disaggregation_mode=DisaggregationMode.PREFILL,
                        disagg_prefill_bootstrap_queue=SimpleNamespace(
                            release_memory_occupation=manager.deregister_buffer_to_engine
                        ),
                    )
                    with get_parallel().override(tp_group=MagicMock()):
                        updater = SchedulerWeightUpdaterManager(
                            tp_worker=None,
                            draft_worker=None,
                            scheduler=scheduler,
                            memory_saver_adapter=MagicMock(),
                            flush_cache=MagicMock(),
                            is_fully_idle=lambda **kw: True,
                        )
                    with self.assertRaises((RuntimeError, OSError)):
                        updater.release_memory_occupation(
                            SimpleNamespace(tags=[GPU_MEMORY_TYPE_KV_CACHE])
                        )
                    self.assertEqual(updater.offload_tags, set())
                    updater.memory_saver_adapter.pause.assert_not_called()
                    self.assertTrue(engine.pd_registration_failed)
                    with self.assertRaisesRegex(RuntimeError, "restart required"):
                        manager.teardown()
                    engine.batch_deregister.assert_called_once_with([10, 20])
                    with self.assertRaisesRegex(RuntimeError, "restart required"):
                        manager.register_buffer_to_engine()

    def test_partial_resume_cannot_discard_kv_or_retry(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.scheduler_components.weight_updater import (
            SchedulerWeightUpdaterManager,
        )

        with self._mooncake_startup([]) as (args, mgr, get_engine, put):
            put.return_value.status_code = 200
            engine = MagicMock(pd_registration_failed=False)
            get_engine.return_value = engine
            engine.batch_register.side_effect = [0, -1]
            engine.batch_deregister.return_value = 0
            manager = mgr(args, DisaggregationMode.PREFILL, None)
            scheduler = SimpleNamespace(
                _engine_paused=False,
                disaggregation_mode=DisaggregationMode.PREFILL,
                disagg_prefill_bootstrap_queue=SimpleNamespace(
                    release_memory_occupation=manager.deregister_buffer_to_engine,
                    resume_memory_occupation=manager.register_buffer_to_engine,
                ),
            )
            with get_parallel().override(tp_group=MagicMock()):
                updater = SchedulerWeightUpdaterManager(
                    tp_worker=None,
                    draft_worker=None,
                    scheduler=scheduler,
                    memory_saver_adapter=MagicMock(),
                    flush_cache=MagicMock(),
                    is_fully_idle=lambda **kw: True,
                )
            with self.assertRaises(ValueError):
                updater.release_memory_occupation(
                    SimpleNamespace(tags=["kv_cache", "unknown"])
                )
            engine.batch_deregister.assert_not_called()
            req = SimpleNamespace(tags=["kv_cache", "kv_cache"])
            with patch("torch.get_device_module"):
                updater.release_memory_occupation(req)
            with self.assertRaisesRegex(RuntimeError, "registration failed"):
                updater.resume_memory_occupation(req)
            self.assertEqual(updater.offload_tags, {"kv_cache"})
            self.assertTrue(updater.memory_transition_failed)
            with self.assertRaisesRegex(RuntimeError, "restart required"):
                updater.resume_memory_occupation(req)
            with self.assertRaisesRegex(RuntimeError, "restart required"):
                manager.teardown()
            engine.batch_deregister.assert_called_once_with([10, 20])

    def test_pause_failure_after_deregistration_requires_restart(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.scheduler_components.weight_updater import (
            SchedulerWeightUpdaterManager,
        )

        queue = MagicMock()
        with get_parallel().override(tp_group=MagicMock()):
            updater = SchedulerWeightUpdaterManager(
                tp_worker=None,
                draft_worker=None,
                scheduler=SimpleNamespace(
                    _engine_paused=False,
                    disaggregation_mode=DisaggregationMode.PREFILL,
                    disagg_prefill_bootstrap_queue=queue,
                ),
                memory_saver_adapter=MagicMock(),
                flush_cache=MagicMock(),
                is_fully_idle=lambda **kw: True,
            )
        updater.memory_saver_adapter.pause.side_effect = RuntimeError(
            "VMM pause failed"
        )
        req = SimpleNamespace(tags=["kv_cache"])
        with self.assertRaisesRegex(RuntimeError, "VMM pause failed"):
            updater.release_memory_occupation(req)
        self.assertFalse(updater.offload_tags)
        with self.assertRaisesRegex(RuntimeError, "restart required"):
            updater.release_memory_occupation(req)
        queue.release_memory_occupation.assert_called_once()

    def test_kv_teardown_after_pause_and_resume(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode

        with self._mooncake_startup([]) as (args, mgr, get_engine, put):
            put.return_value.status_code = 200
            engine = MagicMock(pd_registration_failed=False)
            get_engine.return_value = engine
            engine.batch_register.return_value = 0
            engine.batch_deregister.side_effect = [0, -1]
            manager = mgr(args, DisaggregationMode.PREFILL, None)
            manager.deregister_buffer_to_engine()
            manager.deregister_buffer_to_engine()
            manager.register_buffer_to_engine()
            with self.assertRaisesRegex(RuntimeError, "KV deregistration failed"):
                manager.teardown()
            self.assertTrue(engine.pd_registration_failed)

    def test_non_staging_bootstrap_failure_stops_idle_receiver(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode

        with self._mooncake_startup([], real_receiver=True) as (
            args,
            mgr,
            get_engine,
            _,
        ):
            engine = MagicMock(pd_registration_failed=False)
            engine.batch_register.return_value = 0
            engine.batch_deregister.return_value = 0
            get_engine.return_value = engine
            workers = []

            def fail_route(manager):
                workers.extend(manager._worker_threads)
                raise RuntimeError("route failed")

            with (
                patch.object(mgr, "register_to_bootstrap", fail_route),
                self.assertRaisesRegex(RuntimeError, "route failed"),
            ):
                mgr(
                    args,
                    DisaggregationMode.PREFILL,
                    SimpleNamespace(enable_pd_role_switch=False),
                )
            self.assertTrue(workers)
            self.assertFalse(any(t.is_alive() for t in workers))
            engine.batch_deregister.assert_called_once_with([10, 20])

    def test_mooncake_staging_rollback(self):
        """Only confirmed buffers may be unregistered after a partial startup."""
        from sglang.srt.disaggregation.common import staging_buffer, staging_handler
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.disaggregation.mooncake import conn as mooncake

        with (
            self._mooncake_startup([], staging=True) as (args, mgr, get_engine, _),
            patch.object(
                mooncake, "get_device", return_value=SimpleNamespace(device="cuda")
            ),
            patch.object(
                mooncake,
                "get_schedule",
                return_value=SimpleNamespace(chunked_prefill_size=128),
            ),
            patch.object(mooncake, "run_on_device"),
            patch.object(
                staging_handler, "_get_custom_mem_pool", return_value=(None, None)
            ),
            patch.object(staging_buffer, "StagingBuffer") as allocate,
        ):
            for failed_ptr in (33, None):
                with self.subTest(failed_ptr=failed_ptr):
                    engine = MagicMock(
                        pd_registration_failed=False, pd_staging_owners={}
                    )
                    get_engine.return_value = engine
                    engine.batch_register.side_effect = (
                        lambda ptrs, sizes, failed=failed_ptr: (
                            -1 if ptrs == [failed] else 0
                        )
                    )
                    engine.batch_deregister.return_value = 0
                    buffers = [MagicMock() for _ in range(4)]
                    for ptr, buf in enumerate(buffers, 31):
                        buf.get_ptr.return_value = ptr
                        buf.get_size.return_value = 128
                    allocate.side_effect = buffers
                    with (
                        patch.object(
                            mgr,
                            "register_to_bootstrap",
                            side_effect=RuntimeError("route failed"),
                        ),
                        self.assertRaisesRegex(
                            RuntimeError,
                            "registration failed" if failed_ptr else "route failed",
                        ),
                    ):
                        mgr(args, DisaggregationMode.PREFILL, None)
                    released = [
                        c.args[0] for c in engine.batch_deregister.call_args_list
                    ]
                    if failed_ptr:
                        self.assertEqual(released, [[31], [32], [10, 20]])
                        self.assertEqual(
                            engine.pd_staging_owners, {33: (buffers[2], 128)}
                        )
                        self.assertTrue(engine.pd_registration_failed)
                    else:
                        self.assertEqual(released, [[31], [32], [33], [34], [10, 20]])
                        self.assertFalse(engine.pd_staging_owners)

    def test_decode_staging_retained_on_deregistration_failure(self):
        """The shared engine must own a failed ring even after teardown raises."""
        from sglang.srt.disaggregation.common import staging_buffer, staging_handler
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.disaggregation.mooncake import conn as mooncake

        engine = MagicMock(pd_registration_failed=False, pd_staging_owners={})
        engine.batch_register.return_value = 0
        engine.batch_deregister.return_value = -1
        ring = MagicMock(allocations={}, _scatter_stream=None)
        ring.get_base_ptr.return_value = 41
        ring.get_total_size.return_value = 4096
        with (
            self._mooncake_startup([], staging=True) as (args, mgr, get_engine, _),
            patch.object(
                mooncake, "get_device", return_value=SimpleNamespace(device="cuda")
            ),
            patch.object(
                staging_handler, "_get_custom_mem_pool", return_value=(None, None)
            ),
            patch.object(staging_buffer, "StagingAllocator", return_value=ring),
            patch.object(mgr, "start_decode_thread"),
        ):
            get_engine.return_value = engine
            manager = mgr(args, DisaggregationMode.DECODE, None)
            with self.assertRaisesRegex(RuntimeError, "staging deregistration failed"):
                manager.teardown()
            self.assertTrue(engine.pd_registration_failed)
            self.assertEqual(engine.pd_staging_owners, {41: (ring, 4096)})

    def test_mooncake_bootstrap_retries_exhausted(self):
        """An unpublished Mooncake worker must not report successful startup."""
        manager = self._make_manager()
        manager.defer_bootstrap_registration = True
        with (
            patch("sglang.srt.disaggregation.common.conn.time.sleep"),
            patch("sglang.srt.disaggregation.common.conn.requests.put") as put,
            self.assertRaisesRegex(RuntimeError, "failed to register to bootstrap"),
        ):
            put.return_value.status_code = 503
            manager.register_to_bootstrap()

    def _make_manager(self, dist_init_addr=None):
        """Create a lightweight mock manager that has the attributes needed
        by register_to_bootstrap, without going through CommonKVManager.__init__
        (which requires zmq, ServerArgs model resolution, etc.)."""
        from sglang.srt.disaggregation.common.conn import CommonKVManager

        mgr = MagicMock(spec=CommonKVManager)
        # Bind the real method to the mock
        mgr.register_to_bootstrap = CommonKVManager.register_to_bootstrap.__get__(
            mgr, CommonKVManager
        )
        mgr._register_topology_row = CommonKVManager._register_topology_row.__get__(
            mgr, CommonKVManager
        )

        # Set attributes that register_to_bootstrap reads
        mgr.defer_bootstrap_registration = False
        mgr.dist_init_addr = dist_init_addr
        mgr.bootstrap_host = "127.0.0.1"
        mgr.bootstrap_port = 8765
        mgr.attn_tp_size = 1
        mgr.attn_tp_rank = 0
        mgr.attn_cp_size = 1
        mgr.attn_cp_rank = 0
        mgr.dcp_size = 1
        mgr.attn_dp_size = 1
        mgr.attn_dp_rank = 0
        mgr.pp_size = 1
        mgr.pp_rank = 0
        mgr.system_dp_size = 1
        mgr.system_dp_rank = 0
        mgr.local_ip = "127.0.0.1"
        mgr.rank_port = 12345

        mgr.kv_args = MagicMock()
        mgr.kv_args.page_size = 16
        mgr.kv_args.rust_http_port = None
        # Resolved per-runner value threaded through KVArgs (the payload field).
        mgr.kv_cache_dtype_str = "auto"

        return mgr


if __name__ == "__main__":
    unittest.main()
