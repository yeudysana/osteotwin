from __future__ import annotations

import torch

from osteotwin.recovery.phenotype import (
    FATE_BONE,
    FATE_CARTILAGE,
    FATE_FIBROUS,
    FATE_RESORPTION,
    FATE_TO_PHENOTYPE,
    PHENOTYPE_COUNT,
)

GAMMA_BONE = 0.0375
GAMMA_FIBROUS = 0.10
VELOCITY_THRESHOLD = 3.0


def tissue_fate(gamma_oct: torch.Tensor, fluid_velocity: torch.Tensor) -> torch.Tensor:
    fate = torch.full_like(gamma_oct, FATE_BONE, dtype=torch.long)
    cartilage = (gamma_oct < GAMMA_BONE) & (fluid_velocity >= VELOCITY_THRESHOLD)
    fibrous = (gamma_oct >= GAMMA_BONE) & (gamma_oct < GAMMA_FIBROUS)
    resorption = gamma_oct >= GAMMA_FIBROUS
    fate = torch.where(cartilage, torch.full_like(fate, FATE_CARTILAGE), fate)
    fate = torch.where(fibrous, torch.full_like(fate, FATE_FIBROUS), fate)
    fate = torch.where(resorption, torch.full_like(fate, FATE_RESORPTION), fate)
    return fate


def fate_target(fate: torch.Tensor) -> torch.Tensor:
    phenotype = torch.empty_like(fate)
    for fate_value, phenotype_value in FATE_TO_PHENOTYPE.items():
        phenotype = torch.where(
            fate == fate_value, torch.full_like(fate, phenotype_value), phenotype
        )
    return torch.nn.functional.one_hot(phenotype, PHENOTYPE_COUNT).to(torch.float32)


def mechanistic_update(
    fractions: torch.Tensor,
    gamma_oct: torch.Tensor,
    fluid_velocity: torch.Tensor,
    rate: float,
) -> torch.Tensor:
    target = fate_target(tissue_fate(gamma_oct, fluid_velocity))
    moved = fractions + rate * (target - fractions)
    clamped = moved.clamp_min(0.0)
    return clamped / clamped.sum(dim=1, keepdim=True).clamp_min(1e-8)
