from __future__ import annotations

import torch

from osteotwin.admission.registry import COVARIATE_DIM
from osteotwin.chart import CallusState
from osteotwin.recovery.phenotype import BONE, PHENOTYPE_COUNT

GEOMETRY_DIM = 3
ELEMENT_FEATURE_DIM = PHENOTYPE_COUNT + 2 + GEOMETRY_DIM
STATE_VECTOR_DIM = ELEMENT_FEATURE_DIM + COVARIATE_DIM


def element_features(state: CallusState) -> torch.Tensor:
    return torch.cat(
        [
            state.fractions,
            state.strain.view(-1, 1),
            state.vascularity.view(-1, 1),
            state.geometry,
        ],
        dim=1,
    )


def flatten_state(state: CallusState) -> torch.Tensor:
    pooled = element_features(state).mean(dim=0)
    return torch.cat([pooled, state.covariates])


def bone_volume_fraction(state: CallusState) -> torch.Tensor:
    return state.fractions[:, BONE].mean()


def initial_state(
    num_elements: int,
    covariates: torch.Tensor,
    seed: int,
) -> CallusState:
    generator = torch.Generator().manual_seed(seed)
    fractions = torch.zeros(num_elements, PHENOTYPE_COUNT)
    fractions[:, 0] = 1.0
    strain = 0.08 + 0.02 * torch.rand(num_elements, generator=generator)
    geometry = torch.rand((num_elements, GEOMETRY_DIM), generator=generator) * 0.5 + 0.25
    vascularity = torch.full((num_elements,), 0.1)
    return CallusState(
        fractions=fractions,
        strain=strain,
        geometry=geometry,
        vascularity=vascularity,
        covariates=covariates,
    )
