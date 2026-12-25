"""Static expert placement baked into the weights at load time (opt-in).

MegaMoE finishes when its busiest rank does, and expert popularity is uneven. Given
a permutation per layer (position -> checkpoint expert id), the experts are loaded in
that order and the router's rows and bias are permuted to match, so the router emits
placed ids by itself: no id remap at run time and the same function as before.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import torch

from sglang.srt.environ import envs

_EXPERT = re.compile(
    r"(\.layers\.(\d+)\.(?:block_sparse_moe|mlp)\.experts\.)(\d+)(\..*)"
)
_GATE = re.compile(
    r"\.layers\.(\d+)\.(?:block_sparse_moe|mlp)\.gate\.(?:weight|e_score_correction_bias)$"
)


class ExpertPlacement:
    def __init__(self, order: list[list[int]], num_experts: int):
        for layer, row in enumerate(order):
            if sorted(row) != list(range(num_experts)):
                raise ValueError(
                    f"expert placement: layer {layer} is not a permutation of "
                    f"{num_experts} experts"
                )
        self.order = torch.tensor(order)
        self.position = torch.argsort(self.order, dim=1)

    def apply(self, name: str, weight: torch.Tensor):
        gate = _GATE.search(name)
        if gate is not None:
            order = self.order[int(gate.group(1))].to(weight.device)
            return name, weight.index_select(0, order)
        expert = _EXPERT.search(name)
        if expert is not None:
            layer, expert_id = int(expert.group(2)), int(expert.group(3))
            position = int(self.position[layer, expert_id])
            name = (
                name[: expert.start()] + f"{expert.group(1)}{position}{expert.group(4)}"
            )
        return name, weight


def load_expert_placement(config) -> Optional[ExpertPlacement]:
    path = envs.SGLANG_K3_EXPERT_PLACEMENT.get()
    if not path or not config.is_moe:
        return None
    order = json.loads(Path(path).read_text())["physical_to_logical_map"]
    if len(order) != config.num_hidden_layers:
        raise ValueError(
            f"expert placement covers {len(order)} layers, the model has "
            f"{config.num_hidden_layers}"
        )
    return ExpertPlacement(order, config.num_experts)
