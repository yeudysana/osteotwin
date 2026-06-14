from __future__ import annotations

import torch

STRAIN_THRESHOLD = 0.10
IMPLANT_YIELD = 1.0
DEFAULT_WEIGHTS = (1.0, 0.5, 2.0, 2.0)


def healing_reward(
    healing_progress: torch.Tensor,
    complication: torch.Tensor,
    peak_strain: torch.Tensor,
    implant_stress: torch.Tensor,
    weights: tuple[float, float, float, float] = DEFAULT_WEIGHTS,
    strain_threshold: float = STRAIN_THRESHOLD,
    implant_yield: float = IMPLANT_YIELD,
) -> torch.Tensor:
    clinical = weights[0] * healing_progress + weights[1] * (1.0 - complication)
    strain_penalty = weights[2] * torch.clamp_min(peak_strain - strain_threshold, 0.0)
    implant_penalty = weights[3] * torch.clamp_min(implant_stress - implant_yield, 0.0)
    return clinical - strain_penalty - implant_penalty
