"""Host-side PP prefill checks, including a non-TP-aligned mixed batch."""

import pickle
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from sglang.srt.managers.pp_prefill_layout import PrefillLayout, PrefillLayoutGuard


def batch():
    return NS(
        reqs=[NS(rid=f"private-{i}", mamba_branching_seqlen=None) for i in range(6)],
        prefix_lens=[512 * x for x in (128, 100, 96, 90, 72, 30)],
        extend_lens=[3072] * 4 + [1024, 2963],
        extend_num_tokens=16275,
        mamba_prefill_track_mask_cpu=[True] * 6,
        mamba_track_seqlens_cpu=[None] * 6,
        contains_last_prefill_chunk=True,
    )


def guard_for(b):
    g = PrefillLayoutGuard()
    msg = ({"ok": False, "bad": True}, PrefillLayout.capture(2, b), 16384)
    assert g.receive(pickle.loads(pickle.dumps(msg))) == msg[0]
    return g


@pytest.mark.parametrize("change", ["split", "order", "track", "branch", "last"])
def test_equal_totals(change):
    b = batch()
    g = guard_for(b)
    if change == "split":
        b.prefix_lens[4] -= 512
        b.extend_lens[4] += 512
        b.extend_lens[5] -= 512
    elif change == "order":
        b.reqs.reverse()
    elif change == "track":
        b.mamba_track_seqlens_cpu[0] = 512
    elif change == "branch":
        b.reqs[0].mamba_branching_seqlen = 1024
    else:
        b.contains_last_prefill_chunk = False
    with pytest.raises(RuntimeError, match="mismatch") as err:
        g.check_batch(2, PrefillLayout.capture(2, b))
    assert "private-" not in str(err.value)


def test_padding_and_idle():
    b = batch()
    g = guard_for(b)
    g.check_batch(2, PrefillLayout.capture(2, b))

    def proxy(n):
        return NS(tensors={"hidden_states": NS(shape=(n, 7168))})

    for n in (16275, 16384):
        assert g.expected.check_proxy(proxy(n), n) == n
    for n in (16274, 16275):
        with pytest.raises(RuntimeError, match="proxy mismatch"):
            g.expected.check_proxy(proxy(n), g.sent_rows)
    with pytest.raises(RuntimeError, match="proxy mismatch"):
        g.expected.check_proxy(proxy(16274))
    with pytest.raises(RuntimeError, match="activity"):
        g.check_batch(2, None)
    assert g.receive([]) == []
    assert not g.by_rid and g.sent_rows is None
    g.check_batch(3, None)


@pytest.mark.parametrize(
    "mode", ["fresh", "live", "staged", "session", "storage", "eagle"]
)
def test_bounded_lookup(mode):
    b = batch()
    b.reqs[0].mamba_branching_seqlen = 66560
    g = guard_for(b)
    req = NS(
        rid="private-0",
        kv=NS(holds_kv=mode == "live"),
        session=object() if mode == "session" else None,
        storage_prefetch_last_match_len=70000 if mode == "storage" else None,
        cache_request_handle=object(),
        init_next_round_input=Mock(),
        prefix_len=65536,
        extend_len=3072,
        mamba_branching_seqlen=None,
    )
    cache = NS(
        buffer_pipeline=NS(has_staged=lambda _: mode == "staged"),
        is_eagle=mode == "eagle",
    )
    g.init_fresh_request(req, cache)
    if mode in ("fresh", "eagle"):
        req.init_next_round_input.assert_called_once_with(
            cache, prefix_limit=65536 + int(mode == "eagle")
        )
    else:
        req.init_next_round_input.assert_called_once_with(cache)
    g.align_checkpoints([req])
    assert req.mamba_branching_seqlen == 66560


def test_short_kda_input_before_gather():
    import torch
    from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend

    meta = NS(
        query_start_loc=torch.tensor([0, 16384]),
        logical_num_tokens=16384,
        mamba_cache_indices=None,
        has_mamba_track_mask=True,
        track_conv_indices=torch.tensor([[16381, 16382, 16383]]),
        conv_states_mask_indices=torch.tensor([0]),
    )
    conv = torch.zeros((1, 3, 8))
    backend = NS(
        forward_metadata=meta,
        prefill_graph_metadata=None,
        state_layer_cache=lambda _: NS(conv=[conv], temporal=None),
    )
    with pytest.raises(
        RuntimeError, match="missing QKV rows: logical=16384 physical=16275"
    ):
        KDAAttnBackend.forward_extend(
            backend,
            NS(layer_id=49),
            NS(
                extend_prefix_lens=torch.tensor([0]),
                forward_mode=NS(is_target_verify=lambda: False),
            ),
            torch.empty(16275, 8),
            None,
            None,
        )
    assert not conv.count_nonzero()


def test_transfer_control():
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin

    layout = PrefillLayout.capture(2, batch())
    stage = NS(
        scheduler_stage_metrics=None,
        pp_group=NS(is_first_rank=False),
        _pp_prefill_guard=PrefillLayoutGuard(),
        disagg_prefill_transfer_queue=[NS(rid=r) for r in ("ok", "bad", "local")],
        poll_prefill_transfer_releasable=lambda q: [KVPoll.Success] * len(q),
        _pp_recv_pyobj_from_prev_stage=lambda: (
            {"ok": False, "bad": True},
            layout,
            16384,
        ),
    )
    assert SchedulerPPMixin._pp_pd_get_prefill_transferred_ids(stage) == {
        "ok": False,
        "bad": True,
    }
    stage._pp_prefill_guard.check_batch(2, layout)
