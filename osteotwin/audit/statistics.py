from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass
class BootstrapInterval:
    estimate: float
    lower: float
    upper: float
    p_value: float


def paired_bootstrap(
    first: torch.Tensor,
    second: torch.Tensor,
    resamples: int = 10000,
    seed: int = 0,
) -> BootstrapInterval:
    difference = first - second
    count = difference.shape[0]
    generator = torch.Generator().manual_seed(seed)
    index = torch.randint(0, count, (resamples, count), generator=generator)
    samples = difference[index].mean(dim=1)
    lower = torch.quantile(samples, 0.025)
    upper = torch.quantile(samples, 0.975)
    crossing = (samples <= 0).to(torch.float32).mean()
    p_value = 2.0 * torch.minimum(crossing, 1.0 - crossing)
    return BootstrapInterval(
        estimate=float(difference.mean()),
        lower=float(lower),
        upper=float(upper),
        p_value=float(p_value.clamp(0.0, 1.0)),
    )


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    total = len(p_values)
    reject = [False] * total
    for rank, original in enumerate(order):
        threshold = alpha / (total - rank)
        if p_values[original] <= threshold:
            reject[original] = True
        else:
            break
    return reject


def superadditivity_index(pairwise_drop: float, single_drops: Sequence[float]) -> float:
    denominator = sum(single_drops)
    if abs(denominator) < 1e-8:
        return 0.0
    return pairwise_drop / denominator
