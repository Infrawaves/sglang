"""CPU protocol contracts for Page DCP capability and destination registration."""

import asyncio
import json
import struct
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
import test_register_to_bootstrap as bootstrap_tests
from disagg_test_utils import (
    complete_receiver_setup,
    make_decode_kv_manager,
    prefill_info_stub,
)

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    ParallelInfoState,
)
from sglang.srt.disaggregation.common.header import TransportId, WireCodec
from sglang.srt.disaggregation.common.transfer_lifetime import TransferLifetimeTracker
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVReceiver,
)
from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport
from sglang.srt.disaggregation.mooncake.wire import legacy
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _run_control_message(manager, start_listener, *messages):
    """Feed wire messages through the same control loop, then stop at recv."""

    manager.server_socket = MagicMock(spec=["recv_multipart"])
    manager.server_socket.recv_multipart.side_effect = [*messages, SystemExit]
    with patch(
        "sglang.srt.disaggregation.mooncake.conn.threading.Thread", autospec=True
    ) as thread:
        start_listener()
        try:
            thread.call_args.kwargs["target"](*thread.call_args.kwargs["args"])
        except SystemExit:
            pass


class TestPrefillPageCapability(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            load_balance_method="follow_bootstrap_room", port=30000
        )
        override.install()
        self.addCleanup(override.restore)

    @patch("sglang.srt.disaggregation.common.conn.requests.put")
    def test_page_support_follows_prefill_configuration(self, mock_put):
        mock_put.return_value = MagicMock(status_code=200)
        for layout, backend, speculative, dcp_size, supported in (
            ("token", "mooncake", None, 1, True),
            ("token", "nixl", None, 1, False),
            ("token", "mooncake", "EAGLE", 1, True),
            ("token", "mooncake", None, 2, False),
        ):
            with self.subTest(
                layout=layout,
                backend=backend,
                speculative=speculative,
                dcp_size=dcp_size,
            ):
                override = get_context().override_server_args(
                    dcp_kv_layout=layout,
                    disaggregation_transfer_backend=backend,
                    speculative_algorithm=speculative,
                )
                override.install()
                try:
                    manager = bootstrap_tests.TestRegisterToBootstrap()._make_manager()
                    manager.dcp_size = dcp_size
                    manager.register_to_bootstrap()
                finally:
                    override.restore()
                self.assertIs(
                    mock_put.call_args.kwargs["json"]["supports_dcp_page"], supported
                )
                self.assertNotIn("dcp_kv_layout", mock_put.call_args.kwargs["json"])


class _RouteRequest:
    def __init__(self, *, data=None, query=None):
        self._data = data
        self.query = query or {}

    async def json(self):
        return self._data


class TestBootstrapDcpPageSupport(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        )
        override.install()
        self.addCleanup(override.restore)

    @staticmethod
    def _registration(*, dp_rank=0, tp_rank=0, supports_dcp_page=None):
        data = {
            "attn_tp_size": 2,
            "attn_tp_rank": tp_rank,
            "attn_cp_size": 1,
            "attn_cp_rank": 0,
            "attn_dp_size": 1,
            "attn_dp_rank": dp_rank,
            "pp_size": 1,
            "pp_rank": 0,
            "system_dp_size": 1,
            "system_dp_rank": 0,
            "rank_ip": "127.0.0.1",
            "rank_port": 12345 + tp_rank,
            "page_size": 16,
            "kv_cache_dtype": "auto",
        }
        if supports_dcp_page is not None:
            data["supports_dcp_page"] = supports_dcp_page
        return data

    @staticmethod
    def _static_query():
        return {
            "prefill_dp_rank": "-1",
            "prefill_cp_rank": "-1",
            "target_tp_rank": "-1",
            "target_pp_rank": "-1",
        }

    def test_route_only_returns_page_support_when_requested(self):
        """Preserve the legacy response schema unless page support is requested."""
        legacy_info = {
            "attn_tp_size": 2,
            "attn_cp_size": 1,
            "dp_size": 1,
            "pp_size": 1,
            "page_size": 16,
            "kv_cache_dtype": "auto",
            "follow_bootstrap_room": True,
            "enable_dsa_cache_layer_split": False,
            "prefill_http_port": None,
            "decode_allocation_policy": "early",
            "enable_kv_cache_sharding": False,
            "stores_to_linker": False,
            "target_tp_rank": None,
            "target_tp_ranks": None,
            "target_cp_ranks": None,
            "target_pp_ranks": None,
            "required_dst_info_num": None,
            "required_prefill_response_num": None,
        }
        for supported in (None, False, True):
            with self.subTest(supported=supported):
                with patch.object(CommonKVBootstrapServer, "run"):
                    server = CommonKVBootstrapServer("127.0.0.1", 0)
                for rank in range(2):
                    asyncio.run(
                        server._handle_route_put(
                            _RouteRequest(
                                data=self._registration(
                                    tp_rank=rank, supports_dcp_page=supported
                                )
                            )
                        )
                    )

                for query_fields, support_fields in (
                    ({}, {}),
                    ({"include_dcp_topology": "1"}, {"dcp_size": 1}),
                    ({"include_dcp_page_support": "0"}, {}),
                    (
                        {"include_dcp_page_support": "1"},
                        {"supports_dcp_page": supported},
                    ),
                ):
                    with self.subTest(query_fields=query_fields):
                        response = asyncio.run(
                            server._handle_route_get(
                                _RouteRequest(
                                    query={**self._static_query(), **query_fields}
                                )
                            )
                        )
                        self.assertEqual(response.status, 200)
                        data = json.loads(response.text)
                        self.assertEqual(data, {**legacy_info, **support_fields})
                        if "supports_dcp_page" in support_fields:
                            self.assertIs(data["supports_dcp_page"], supported)

    @staticmethod
    def _drain_parallel_info(manager, bootstrap_addr):
        # The topology GET runs on an executor; step until it has landed.
        for _ in range(1000):
            state = manager.try_ensure_parallel_info(bootstrap_addr)
            if state != ParallelInfoState.PENDING:
                return state
            time.sleep(0.005)
        raise AssertionError("topology fetch never completed")

    def test_decode_checks_page_support_before_caching_prefill_info(self):
        bootstrap_addr = "127.0.0.1:30000"
        prefill_info = {
            "attn_tp_size": 1,
            "attn_cp_size": 1,
            "dp_size": 1,
            "pp_size": 1,
            "page_size": 16,
            "kv_cache_dtype": "auto",
            "follow_bootstrap_room": True,
        }
        for decode_layout, support_fields, accepted in (
            ("page", {}, False),
            ("page", {"supports_dcp_page": None}, False),
            ("page", {"supports_dcp_page": False}, False),
            ("page", {"supports_dcp_page": True}, True),
            ("token", {}, True),
            ("token", {"supports_dcp_page": False}, True),
        ):
            with self.subTest(
                decode_layout=decode_layout, support_fields=support_fields
            ):
                manager = make_decode_kv_manager(
                    self,
                    kv_args=SimpleNamespace(page_size=16),
                    dcp_size=2,
                    is_mla_backend=True,
                    supported_versions=MooncakeKVManager.supported_versions,
                    kv_cache_dtype_str="auto",
                    dcp_kv_layout=decode_layout,
                )
                manager._resolve_rank_mapping = MagicMock()
                manager._fetch_parallel_info_payload = MagicMock(
                    return_value={**prefill_info, **support_fields}
                )

                # The topology fetch runs on the manager's executor; the first
                # call submits it and _drain_parallel_info waits for it.
                manager.try_ensure_parallel_info(bootstrap_addr)
                if accepted:
                    self.assertEqual(
                        self._drain_parallel_info(manager, bootstrap_addr),
                        ParallelInfoState.READY,
                    )
                    cached_info = manager.prefill_info_table[bootstrap_addr]
                    self.assertEqual(
                        cached_info.supports_dcp_page,
                        support_fields.get("supports_dcp_page", False),
                    )
                    self.assertEqual(
                        manager.try_ensure_parallel_info(bootstrap_addr),
                        ParallelInfoState.READY,
                    )
                else:
                    with self.assertRaisesRegex(
                        RuntimeError, "DCP page transfer support"
                    ):
                        self._drain_parallel_info(manager, bootstrap_addr)
                    self.assertEqual(manager.prefill_info_table, {})
                    manager._resolve_rank_mapping.assert_not_called()

                manager._fetch_parallel_info_payload.assert_called_once_with(
                    bootstrap_addr
                )

    def test_route_lookup_requests_page_support(self):
        session = MagicMock()
        session.get.return_value = MagicMock(status_code=200, json=lambda: {})
        with patch(
            "sglang.srt.disaggregation.common.conn._get_bootstrap_session",
            return_value=session,
        ):
            CommonKVManager._fetch_parallel_info_payload("127.0.0.1:30000")
        query = parse_qs(urlsplit(session.get.call_args.args[0]).query)
        self.assertEqual(query.get("include_dcp_page_support"), ["1"])
        self.assertEqual(query.get("include_dcp_topology"), ["1"])

    def test_token_and_page_share_cached_registration_and_room_metadata(self):
        bootstrap_addr = "127.0.0.1:30000"
        for layout, version in (
            ("token", 0),
            ("page", 0),
            ("token", 1),
            ("token", 2),
            ("page", 2),
        ):
            with self.subTest(layout=layout, transport_ver=version):
                manager = object.__new__(MooncakeKVManager)
                manager.connection_lock = threading.Lock()
                manager.connection_pool = {}
                manager._init_decode_handshake_state()
                self.addCleanup(manager._bootstrap_executor.shutdown, wait=True)
                self.addCleanup(manager._parallel_info_executor.shutdown, wait=True)
                manager.request_status = {}
                manager.required_prefill_response_num_table = {}
                manager.prefill_response_tracker = {}
                manager.addr_to_rooms_tracker = {bootstrap_addr: set()}
                manager._deferred_ack_targets = {}
                manager._deferred_ack_poisoned_rooms = set()
                manager._staging_outstanding = {}
                manager.kv_args = SimpleNamespace(
                    kv_data_ptrs=[4096],
                    aux_data_ptrs=[],
                    state_data_ptrs=[],
                    state_item_lens=[],
                    state_dim_per_tensor=[],
                    state_layer_ids=[],
                    kv_layer_ids=[0],
                    engine_rank=0,
                    kv_item_lens=[64],
                    page_size=16,
                    num_draft_entries=0,
                    draft_rows_dcp_collapsed=False,
                )
                manager.attn_tp_size = manager.dcp_size = 2
                manager.dcp_rank = 0
                manager.dcp_kv_layout = layout
                manager.is_mla_backend = True
                manager.enable_staging = manager.exchange_aux_item_lens = False
                manager.decode_enable_radix_cache = False
                manager.local_ip, manager.rank_port = "127.0.0.1", 30001
                manager.get_session_id = lambda: "session"
                manager._peer_sessions = {}
                manager.wire_codec = WireCodec(
                    transport=TransportId.MOONCAKE,
                    versions=manager.supported_versions,
                    bodies=manager.wire_bodies,
                )
                manager.prefill_info_table = {
                    bootstrap_addr: prefill_info_stub(
                        aux_item_lens=None,
                        header_ver=int(version > 0),
                        transport_ver=version,
                    )
                }
                socket = MagicMock()
                with (
                    patch.object(
                        MooncakeKVReceiver,
                        "_get_bootstrap_info_from_server",
                        return_value={"rank_ip": "127.0.0.1", "rank_port": 30000},
                    ) as lookup,
                    patch.object(
                        MooncakeKVReceiver,
                        "_connect_to_bootstrap_server",
                        return_value=(socket, threading.Lock()),
                    ),
                ):
                    for room in (9, 10):
                        receiver = MooncakeKVReceiver(manager, bootstrap_addr, room)
                        receiver.init(0)
                        complete_receiver_setup(receiver)
                        self.assertEqual(
                            manager.request_status[room], KVPoll.WaitingForInput
                        )
                        receiver.send_metadata(
                            np.array([1], dtype=np.int32), aux_index=0
                        )

                lookup.assert_called_once()
                messages = [
                    call.args[0] for call in socket.send_multipart.call_args_list
                ]
                self.assertEqual(len(messages), 3)
                registration = manager._parse_prefill_inbound(messages[0])
                self.assertEqual(registration.dcp_kv_layout, layout)
                self.assertEqual(registration.dst_kv_item_lens, [64])
                self.assertEqual(registration.num_draft_entries, 0)
                self.assertEqual(
                    manager.peer_wire_version(
                        manager.local_ip, manager.rank_port
                    ).transport_ver,
                    version,
                )
                for room, frames in zip((9, 10), messages[1:]):
                    transfer = manager._parse_prefill_inbound(frames)
                    self.assertEqual(transfer.room, room)
                    self.assertEqual(transfer.mooncake_session_id, "session")
                    np.testing.assert_array_equal(transfer.dst_kv_indices, [1])
                if version == 0:
                    suffix = [b"page", b"0", b"0"] if layout == "page" else [b"0", b"0"]
                    self.assertEqual(
                        messages[0][20:], [struct.pack("Q", 64), b"0", *suffix]
                    )
                    self.assertEqual([len(m) for m in messages[1:]], [10, 10])
                    old = legacy.parse_register(
                        messages[0][:22] + [layout.encode("ascii")]
                    )
                    self.assertEqual(old.dcp_kv_layout, layout)
                    self.assertIsNone(old.num_draft_entries)

    def test_prefill_registers_decode_layout_and_validates_geometry(self):
        manager = object.__new__(MooncakeKVManager)
        manager.dcp_kv_layout = "token"
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.server_args = SimpleNamespace(enable_pd_role_switch=False)
        manager._worker_threads = []
        manager._stopped = False
        manager.kv_args = SimpleNamespace(
            page_size=4,
            num_draft_entries=0,
            kv_item_lens=[8],
            kv_layer_ids=[0],
            aux_data_ptrs=[],
            state_types=[],
        )
        manager.dcp_size = 1
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.decode_kv_args_table = {}
        manager._peers = {}
        manager.transport = MooncakeTransport(engine=MagicMock())
        manager.failed_session_probes = {}
        manager.enable_deferred_decode_kv_release = True
        manager._deferred_ack_targets = {}
        manager._deferred_ack_poisoned_rooms = set()
        manager._staging_outstanding = {}
        manager.transfer_infos = {}
        manager.local_ip = "127.0.0.1"
        manager.rank_port = 30000
        manager._send_multipart_locked = MagicMock()
        manager.session_lock = threading.Lock()
        manager.failed_sessions = {"session"}
        manager.session_failures = {"session": 1}
        manager.state_layout_rejections = {}
        manager.state_strides_validated = set()
        manager._init_dcp_pack_buffers_once = MagicMock()
        # Legacy K31 page registration without the trailing U draft fields.
        message = [
            b"None",
            b"127.0.0.1",
            b"30001",
            b"session",
            struct.pack("Q", 4096),
            b"",
            b"",
            b"",  # KV, aux, aux lengths, state
            b"0",
            b"2",
            b"12",
            b"",
            b"",
            struct.pack("I", 0),
            b"",
            b"",
            b"",
            b"2",
            b"0",
            b"",  # staging, DCP size/rank, slot ids
            struct.pack("Q", 12),
            b"0",
            b"page",
        ]

        manager.request_status = {}
        manager.req_to_decode_prefix_len = {}
        manager.failure_records = {}
        manager.failure_lock = threading.Lock()
        manager._transfer_lifetime = TransferLifetimeTracker()
        manager._abort_drain_lock = threading.RLock()
        manager._prefill_unique_rank = lambda: 0
        manager._kv_replica_factor = 1

        def room(num, session):
            return [
                str(num).encode(),
                b"127.0.0.1",
                b"30001",
                session,
                struct.pack("I", 1),
                b"0",
                b"",
                b"1",
            ]

        healthy = message.copy()
        healthy[3] = b"healthy"
        healthy[10] = b"8"
        healthy[20] = struct.pack("Q", 8)
        retry = healthy.copy()
        retry[3] = b"session"
        with self.assertLogs("sglang.srt.disaggregation.mooncake.conn", "ERROR"):
            _run_control_message(
                manager,
                manager.start_prefill_thread,
                retry,
                room(4, b"session"),
                message,
                room(1, b"session"),
                [b"ABORT", b"1", b"127.0.0.1", b"30001", b"7"],
                healthy,
                room(2, b"healthy"),
                retry,
                room(3, b"session"),
                retry.copy(),  # An equivalent healthy re-registration keeps room 3 valid.
            )
        self.assertEqual(
            manager.request_status,
            {
                1: KVPoll.Failed,
                2: KVPoll.WaitingForInput,
                3: KVPoll.WaitingForInput,
                4: KVPoll.WaitingForInput,
            },
        )
        self.assertNotEqual(
            manager.transfer_infos[4]["session"].registration_epoch,
            manager.decode_kv_args_table["session"].registration_epoch,
        )
        self.assertEqual(
            manager.transfer_infos[3]["session"].registration_epoch,
            manager.decode_kv_args_table["session"].registration_epoch,
        )
        self.assertIn("KV geometry differs", manager.failure_records[1])
        self.assertTrue(manager._transfer_lifetime.is_drained(1))
        self.assertFalse(manager._transfer_lifetime.open(1))
        self.assertEqual(
            [call.args[1] for call in manager._send_multipart_locked.call_args_list],
            [
                [b"1", str(int(KVPoll.Failed)).encode(), b"0"],
                [b"ABORT_ACK", b"1", b"0", b"7"],
            ],
        )
        self.assertEqual(
            manager.decode_kv_args_table["session"].dcp_kv_layout,
            "page",
        )
        manager._init_dcp_pack_buffers_once.assert_not_called()
        self.assertNotIn("session", manager.failed_sessions)
        self.assertNotIn("session", manager.session_failures)

        token_message = healthy[:22]
        token_message[3] = b"token-session"
        _run_control_message(manager, manager.start_prefill_thread, token_message)
        manager._init_dcp_pack_buffers_once.assert_called_once_with(
            2, include_draft=True
        )
        self.assertEqual(manager.decode_kv_args_table["session"].dcp_kv_layout, "page")
        self.assertEqual(
            manager.decode_kv_args_table["token-session"].dcp_kv_layout, "token"
        )


if __name__ == "__main__":
    unittest.main()
