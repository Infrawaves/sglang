"""Launch-only checks for the opt-in two-node B200 prefill path."""

import json


def validate_reader(model, parallel, disagg, capability, *, dummy=False):
    """Check the resolved reader topology. Never select or change a Seed."""
    if dummy:
        if (
            model.load_format != "dummy"
            or model.remote_instance_weight_loader_seed_instance_ip
            or model.remote_instance_weight_loader_start_seed_via_transfer_engine
        ):
            raise ValueError("Dummy PP2 requires dummy weights and no Seed endpoint")
    elif not (
        model.load_format == "remote_instance"
        and model.remote_instance_weight_loader_backend == "transfer_engine"
        and model.remote_instance_weight_loader_seed_instance_ip
        and model.remote_instance_weight_loader_seed_instance_service_port
    ):
        raise ValueError("Seed PP2 requires a remote_instance transfer_engine reader")
    if not (
        capability == (10, 0)
        and not model.is_startup_weight_load_overlap
        and disagg.disaggregation_mode == "prefill"
        and disagg.disaggregation_transfer_backend == "mooncake"
        and parallel.nnodes == parallel.pp_size == 2
        and parallel.tp_size == parallel.moe_ep_size == parallel.attn_dcp_size == 8
        and parallel.node_rank == parallel.pp_rank
        and 0 <= parallel.pp_rank < 2
        and 0 <= parallel.tp_rank < 8
    ):
        raise ValueError(
            "PP2 startup requires two SM100 nodes, TP8 EP8 DCP8, "
            "Mooncake prefill and serial weight loading"
        )
    return parallel.pp_rank * parallel.tp_size + parallel.tp_rank


def rank_plan(raw: str, rank: int):
    """Consume measured sizes only. Do not broadcast a single-stage plan."""
    if not raw:
        return ()
    plans = json.loads(raw)
    if not isinstance(plans, dict) or set(plans) != {str(i) for i in range(16)}:
        raise ValueError("Expected one host allocation plan for each of ranks 0..15")
    for sizes in plans.values():
        if (
            not isinstance(sizes, list)
            or not sizes
            or any(type(n) is not int or n <= 0 for n in sizes)
        ):
            raise ValueError("Host pool plans require positive integer byte sizes")
    return tuple(plans[str(rank)])
