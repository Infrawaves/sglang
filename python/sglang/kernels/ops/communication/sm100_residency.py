"""Residency margin for SM100 fused GEMM + collective kernels."""

from __future__ import annotations

import torch


def reserve_resident_clusters(resident_capacity, reserved_sms, device):
    """Clusters to launch when reserved_sms SMs stay free for other streams.

    The fused AG + GEMM (exit grid barrier) and GEMM + RS (cooperative launch)
    kernels need their whole grid co-resident. Their capacity is measured on an
    idle device, so a concurrent kernel on another stream (e.g. a PP NCCL
    send/recv) holding one SM leaves a full-capacity grid unable to complete.
    Drop the clusters those SMs host at the measured cluster density."""
    if reserved_sms <= 0:
        return resident_capacity
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    reserved_clusters = -(-reserved_sms * resident_capacity // sm_count)
    return max(resident_capacity - reserved_clusters, 1)
