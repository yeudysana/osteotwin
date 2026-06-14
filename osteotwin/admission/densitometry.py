from __future__ import annotations

import torch

CORTICAL_COEFFICIENT = 2065.0
CORTICAL_EXPONENT = 3.09
TRABECULAR_COEFFICIENT = 1904.0
TRABECULAR_EXPONENT = 1.64
CORTICAL_DENSITY_THRESHOLD = 1.0
DEFAULT_POISSON = 0.3


def cortical_mask(density: torch.Tensor) -> torch.Tensor:
    return density >= CORTICAL_DENSITY_THRESHOLD


def modulus_from_density(density: torch.Tensor, heterogeneous: bool = True) -> torch.Tensor:
    clamped = density.clamp_min(1e-4)
    cortical = CORTICAL_COEFFICIENT * clamped.pow(CORTICAL_EXPONENT)
    trabecular = TRABECULAR_COEFFICIENT * clamped.pow(TRABECULAR_EXPONENT)
    heterogeneous_modulus = torch.where(cortical_mask(density), cortical, trabecular)
    if heterogeneous:
        return heterogeneous_modulus
    return torch.full_like(density, float(heterogeneous_modulus.mean()))


def poisson_ratio(density: torch.Tensor) -> torch.Tensor:
    return torch.full_like(density, DEFAULT_POISSON)
