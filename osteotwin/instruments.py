from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def stacked_mlp(
    widths: Sequence[int],
    activation: type[nn.Module] = nn.ReLU,
    final_activation: bool = False,
) -> nn.Sequential:
    if len(widths) < 2:
        raise ValueError("stacked_mlp needs at least an input and output width")
    layers: list[nn.Module] = []
    last = len(widths) - 2
    for index in range(len(widths) - 1):
        layers.append(nn.Linear(widths[index], widths[index + 1]))
        if index < last or final_activation:
            layers.append(activation())
    return nn.Sequential(*layers)


def segment_sum(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    out = values.new_zeros((size, *tuple(values.shape[1:])))
    shape = [index.shape[0]] + [1] * (values.dim() - 1)
    expanded = index.view(shape).expand_as(values)
    return out.scatter_add(0, expanded, values)


def segment_mean(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    totals = segment_sum(values, index, size)
    counts = segment_sum(torch.ones_like(values), index, size).clamp_min(1.0)
    return totals / counts
