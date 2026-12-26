"""Unified-memory PD transfer ordering: pages a transfer reads or writes move
like any page unfinished work touches, waited for on the host, and a transfer
never changes pricing.
"""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Set
from unittest import mock

import numpy as np
import torch
from disagg_test_utils import make_decode_kv_manager

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common.conn import CommonKVReceiver
from sglang.srt.disaggregation.common.transfer_lifetime import TransferLifetimeTracker
from sglang.srt.disaggregation.decode import DecodeRequest, DecodeTransferQueue
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, MooncakeKVSender
from sglang.srt.disaggregation.prefill import _send_done, _send_peer
from sglang.srt.disaggregation.utils import (
    end_network_transfer,
    record_network_transfer,
)
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    chain_snapshot,
    hold_every_band,
    release_every_band,
    setup_allocator_context,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _tri_pool():
    setup_allocator_context()
    bundle = build_unified_bundle(
        UnifiedGeometry(
            chain="tri",
            full_layer_ids=(0,),
            swa_layer_ids=(1,),
            state_layer_ids=(2,),
            lazy=True,
            device="cpu",
        )
    )
    allocator = bundle.token_to_kv_pool_allocator
    return allocator, allocator.storage


def _physical_pages(band, ids) -> list:
    pages = band.ids.virtual_to_physical[ids // band.page_size] * band.page_size
    return (pages // band.pool_page_size).tolist()


def _record(allocator, req, pages, *, writes, peer="peer"):
    record_network_transfer(
        allocator.storage,
        req,
        peer=peer,
        writes=writes,
        page_indices=np.array(pages, dtype=np.int32),
        page_size=allocator.page_size,
    )


def _waiter(storage):
    """A network waiter standing in for the engine: done at once, recording
    each wait's peers."""
    calls = []
    storage.set_network_waiter(
        lambda transfers: calls.append([t.peer for t in transfers])
    )
    return calls


class TestNetworkTransfers(CustomTestCase):
    def test_closed_after_failed_transfer_moves_to_quarantine(self):
        """The page mover must wait for this receive's ACK even after timeout."""
        manager = make_decode_kv_manager(
            self, requires_transfer_drain=True, enable_deferred_decode_kv_release=True
        )
        receiver = CommonKVReceiver(manager, "prefill:8998", 7)
        receiver.bootstrap_infos = [{"rank_ip": "127.0.0.1", "rank_port": 2001}]
        manager.update_status(7, KVPoll.Failed)
        req = FakeReq(rid="r0", bootstrap_room=7)
        request = DecodeRequest(req=req, kv_receiver=receiver)
        queue = object.__new__(DecodeTransferQueue)
        queue.enable_staging = queue.enable_host_receive = False
        queue.deferred_kv_release_timeout = 1.0
        queue._deferred_releases = IndexedReqList(
            ListKind.PD_RELEASING, req_of=lambda entry: entry[0].req
        )
        with (
            mock.patch.object(receiver, "_try_send_cached_abort", return_value=True),
            mock.patch(
                "sglang.srt.disaggregation.decode.time.monotonic", return_value=10.0
            ) as clock,
        ):
            # Published but not yet in the release queue.
            self.assertFalse(queue._receive_done(request))
            queue._defer_release(request)
            clock.return_value = 12.0
            generation = receiver._abort_generation
            manager.note_abort_ack(7, 0, generation - 1)
            self.assertFalse(queue._receive_done(request))
            manager.note_abort_ack(7, 0, generation)
            self.assertTrue(queue._receive_done(request))

    def test_reopens_when_middle_sent_request_is_retired_without_final_chunk(self):
        """A cancelled middle send keeps its source row until its lease drains."""
        manager = object.__new__(MooncakeKVManager)
        manager.request_status = {42: KVPoll.Transferring}
        manager._transfer_lifetime = TransferLifetimeTracker()
        manager._transfer_lifetime.open(42)
        sender = object.__new__(MooncakeKVSender)
        sender.kv_mgr, sender.bootstrap_room = manager, 42
        peer = _send_peer(sender)
        self.assertTrue(manager._transfer_lifetime.try_acquire(42))
        manager.note_send_enqueued(42)
        self.assertFalse(_send_done(peer))
        manager.update_status(42, KVPoll.Failed)
        self.assertFalse(_send_done(peer))
        manager._transfer_lifetime.release(42)
        self.assertTrue(_send_done(peer))

    def test_transfers_never_change_pricing_or_block_a_band(self):
        """A rank prices its pool from counts and geometry only, whatever its
        transfers are doing: rank 0 prices another stage from the same."""
        allocator, storage = _tri_pool()
        owner, state = allocator.full_attn_allocator, allocator.mamba_allocator
        ids = owner.alloc(8 * allocator.page_size)
        owner.free(ids[: 2 * allocator.page_size])
        slots = state.alloc(2)
        before = chain_snapshot(allocator)
        req = SimpleNamespace(rid="r0", bootstrap_room=1)
        _record(allocator, req, _physical_pages(owner, ids[-1:]), writes=True)
        record_network_transfer(
            allocator.storage,
            req,
            peer="peer",
            writes=True,
            page_indices=np.array([], dtype=np.int32),
            page_size=allocator.page_size,
            state_types=[StateType.MAMBA],
            state_indices=[[np.array(_physical_pages(state, slots[:1]))]],
        )
        self.assertEqual(chain_snapshot(allocator), before)
        self.assertFalse(any(m.moves_blocked() for m in allocator.members))
        self.assertFalse(any(m.fixed_pages() for m in allocator.members))
        end_network_transfer(allocator.storage, req)
        self.assertEqual(chain_snapshot(allocator), before)

    def test_a_read_page_moves_and_its_old_row_waits_for_the_transfer(self):
        """A send's row moves like a page a forward reads; the row it vacates
        is not handed out until the send is released."""
        allocator, storage = _tri_pool()
        owner = allocator.full_attn_allocator
        page = allocator.page_size
        ids = owner.alloc(8 * page)
        # The page nearest the frontier is the first a compaction moves.
        top = _physical_pages(owner, ids[:1])
        req = SimpleNamespace(rid="r0", bootstrap_room=1)
        _record(allocator, req, top, writes=False)
        owner.free(ids[2 * page : 6 * page])  # interior holes
        self.assertGreater(owner.flush_opportunistic(), 0)
        self.assertNotEqual(_physical_pages(owner, ids[:1]), top, "it moved")
        self.assertIn(top[0], owner.usage.pending_pages)
        self.assertNotIn(top[0], owner._free_pages_snapshot())
        end_network_transfer(allocator.storage, req)
        owner.flush_opportunistic()
        self.assertNotIn(top[0], owner.usage.pending_pages)

    def test_only_a_needed_move_takes_a_written_page(self):
        """An opportunistic flush leaves a page a receive still writes; a
        flush an allocation needs moves it after waiting on the host for the
        receive."""
        allocator, storage = _tri_pool()
        calls = _waiter(storage)
        owner = allocator.full_attn_allocator
        page = allocator.page_size
        ids = owner.alloc(8 * page)
        # The page nearest the frontier is the first a compaction moves.
        top = _physical_pages(owner, ids[:1])
        req = SimpleNamespace(rid="r0", bootstrap_room=1)
        _record(allocator, req, top, writes=True)
        owner.free(ids[2 * page : 6 * page])  # interior holes
        self.assertEqual(owner.flush_opportunistic(), 0)
        self.assertEqual(_physical_pages(owner, ids[:1]), top)
        self.assertEqual(calls, [])
        self.assertGreater(owner.flush_for_allocation(), 0)
        self.assertEqual(calls, [["peer"]])
        self.assertNotEqual(_physical_pages(owner, ids[:1]), top)

    def test_releasing_the_row_ends_the_transfer(self):
        """A request aborted mid-transfer never commits; releasing its row
        ends every one of its transfers."""
        allocator, storage = _tri_pool()
        owner = allocator.full_attn_allocator
        ids = owner.alloc(4)
        req = SimpleNamespace(rid="r0", bootstrap_room=1, kv=ReqKvInfo())
        self.assertIsNotNone(storage.acquire([req]))
        _record(allocator, req, _physical_pages(owner, ids[:1]), writes=True)
        _record(allocator, req, _physical_pages(owner, ids[1:2]), writes=True)
        transfers = [use.release for use in owner.usage.transfers()]
        self.assertEqual(len(transfers), 2)
        self.assertFalse(any(t.released for t in transfers))
        storage.release_row(req)
        self.assertTrue(all(t.released for t in transfers))
        self.assertFalse(storage._network_transfers)


class TestTransfersBelongToTheRequestNotItsRid(CustomTestCase):
    """Ending one of two requests sharing a ``rid`` ends only its own
    transfers and receive hold."""

    def _two_requests(self, storage):
        old = SimpleNamespace(rid="r0", bootstrap_room=1, kv=ReqKvInfo())
        new = SimpleNamespace(rid="r0", bootstrap_room=2, kv=ReqKvInfo())
        self.assertIsNotNone(storage.acquire([old]))
        self.assertIsNotNone(storage.acquire([new]))
        return {"old": old, "new": new}

    def _ending_one_keeps_the_others_receive(self, ended: str, kept: str):
        allocator, storage = _tri_pool()
        calls = _waiter(storage)
        owner = allocator.full_attn_allocator
        page = allocator.page_size
        ids = owner.alloc(8 * page)
        # The page nearest the frontier is the first a compaction moves.
        top = _physical_pages(owner, ids[:1])
        reqs = self._two_requests(storage)
        _record(
            allocator,
            reqs[ended],
            _physical_pages(owner, ids[page : page + 1]),
            writes=True,
            peer=ended,
        )
        _record(allocator, reqs[kept], top, writes=True, peer=kept)
        owner.free(ids[2 * page : 6 * page])  # interior holes
        storage.release_row(reqs[ended])
        # The kept request's receive still writes the top page.
        self.assertEqual(owner.flush_opportunistic(), 0)
        self.assertEqual(_physical_pages(owner, ids[:1]), top)
        self.assertGreater(owner.flush_for_allocation(), 0)
        self.assertEqual(calls, [[kept]])
        storage.release_row(reqs[kept])
        self.assertFalse(storage._network_transfers)

    def test_the_old_request_ending_keeps_the_new_receive(self):
        self._ending_one_keeps_the_others_receive("old", "new")

    def test_the_new_request_ending_keeps_the_old_receive(self):
        self._ending_one_keeps_the_others_receive("new", "old")

    def test_the_old_request_ending_keeps_the_new_unpublished_hold(self):
        allocator, storage = _tri_pool()
        owner = allocator.full_attn_allocator
        page = allocator.page_size
        ids = owner.alloc(8 * page)
        reqs = self._two_requests(storage)
        old, new = reqs["old"], reqs["new"]
        _record(
            allocator, old, _physical_pages(owner, ids[page : page + 1]), writes=True
        )
        storage.requests.req_to_token[new.kv.req_pool_idx, :page] = ids[:page]
        storage.hold_receive_rows(new, token_start=0, token_end=page, signal=None)
        owner.free(ids[2 * page : 6 * page])  # interior holes
        storage.release_row(old)
        self.assertTrue(owner.usage.holds_receive_rows())
        self.assertEqual(owner.flush_opportunistic(), 0)
        storage.end_receive_hold(new)
        self.assertFalse(owner.usage.holds_receive_rows())
        self.assertGreater(owner.flush_opportunistic(), 0)
        self.assertFalse(storage._receive_holds)


class TestUnifiedAllocatorsPublishTheTransferContract(CustomTestCase):
    """The unified allocator must translate virtual IDs before PD transfer.

    Inheriting the static allocator's identity would put virtual IDs on the
    wire and silently corrupt KV. Every event that orders a sub-pool's page
    moves must reach every band of every chain.
    """

    # The layers of each chain shape: full + window, full + state, all three.
    _CHAINS = {
        "swa": dict(swa_layer_ids=(1,)),
        "mamba": dict(state_layer_ids=(1,)),
        "tri": dict(swa_layer_ids=(1,), state_layer_ids=(2,)),
    }

    @classmethod
    def _chain(cls, chain: str) -> ChainAllocator:
        setup_allocator_context()
        bundle = build_unified_bundle(
            UnifiedGeometry(
                chain=chain,
                full_layer_ids=(0,),
                lazy=True,
                device="cpu",
                **cls._CHAINS[chain],
            )
        )
        return bundle.token_to_kv_pool_allocator

    @staticmethod
    def _sub_pools(alloc: ChainAllocator) -> Set[str]:
        return {band.name for band in alloc.arena.bands}

    def test_transfer_translate_is_not_inherited_identity(self):
        virtual = torch.tensor([1, 3], dtype=torch.int32)
        with get_parallel().override(attn_dcp_size=1):
            alloc = object.__new__(ChainAllocator)
            alloc.full_attn_allocator = SimpleNamespace(
                ids=SimpleNamespace(translate=lambda ids: ids + 16),
                shards_under_dcp=True,
            )
            physical = alloc.translate_kv_indices_for_transfer(virtual)
        self.assertEqual(physical.dtype, torch.int64)
        self.assertEqual(physical.tolist(), [17, 19])

    def test_transfers_block_nothing_and_holding_still_does(self):
        """Network transfers order moves without blocking a band; holding
        every band still keeps each in place."""
        for chain in self._CHAINS:
            with self.subTest(chain=chain):
                alloc = self._chain(chain)
                owner = alloc.full_attn_allocator

                def capacity_keys():
                    return alloc.pricing_snapshot()

                ids = owner.alloc(alloc.page_size)
                keys = capacity_keys()
                pages = owner.ids.virtual_to_physical[ids[:1] // owner.page_size]
                req = SimpleNamespace(rid="r0", bootstrap_room=1)
                _record(alloc, req, pages.tolist(), writes=True)
                self.assertFalse(any(m.moves_blocked() for m in alloc.members))
                self.assertEqual(capacity_keys(), keys)
                end_network_transfer(alloc.storage, req)
                self.assertEqual(capacity_keys(), keys)
                hold_every_band(alloc)
                # A hold fixes live pages: a band with none has nothing to keep.
                self.assertTrue(
                    all(m.moves_blocked() for m in alloc.members if m.live_page_count)
                )
                self.assertNotEqual(capacity_keys(), keys)
                release_every_band(alloc)
                self.assertFalse(any(m.moves_blocked() for m in alloc.members))

    def test_every_ordering_event_reaches_every_member(self):
        """Every member that can relocate pages must hear each event its moves
        wait on: a member that misses a forward's event may move a page the
        forward still reads or writes. Recurrent state is written by its own
        kernels, so its member gets the state slots, not the token ids."""
        for chain in self._CHAINS:
            alloc = self._chain(chain)
            received = {m.sub_pool_name: {} for m in alloc.members}
            with ExitStack() as stack:
                for member in alloc.members:
                    got = received[member.sub_pool_name]
                    for name, hook in (
                        ("set_latest_forward_done_event", "forward_done"),
                        ("set_inflight_forward", "inflight"),
                    ):
                        stack.enter_context(
                            mock.patch.object(
                                member,
                                name,
                                side_effect=lambda *args, got=got, hook=hook, **_: (
                                    got.__setitem__(hook, args[-1])
                                ),
                            )
                        )
                event, ids = object(), torch.tensor([5, 6])
                alloc.set_latest_forward_done_event(event)
                alloc.set_inflight_forward(event, ids, torch.tensor([3]))
            for hook in ("forward_done", "inflight"):
                with self.subTest(chain=chain, hook=hook):
                    self.assertEqual(
                        {name for name, got in received.items() if hook in got},
                        self._sub_pools(alloc),
                        f"{chain} does not send {hook} to every member",
                    )
            with self.subTest(chain=chain, hook="inflight ids"):
                for name, got in received.items():
                    if name == "mamba":
                        self.assertEqual(got["inflight"].tolist(), [3])
                    else:
                        self.assertEqual(got["inflight"].tolist(), [5, 6])

    def test_swa_chain_translates_the_swa_side_separately(self):
        """The SWA sub-pool runs its OWN compaction, so a full-side physical id
        does not name the SWA page holding the same virtual token: the transfer
        translate must go through the SWA sub-pool's own table."""
        virtual = torch.tensor([1, 3], dtype=torch.int32)
        with get_parallel().override(attn_dcp_size=1):
            alloc = object.__new__(ChainAllocator)
            alloc.full_attn_allocator = SimpleNamespace(
                ids=SimpleNamespace(translate=lambda ids: ids + 16)
            )
            alloc.swa_attn_allocator = SimpleNamespace(
                ids=SimpleNamespace(translate=lambda ids: ids + 32),
            )
            physical = alloc.translate_swa_indices_for_transfer(virtual)
        self.assertEqual(physical.dtype, torch.int64)
        self.assertEqual(physical.tolist(), [33, 35])


if __name__ == "__main__":
    unittest.main()
