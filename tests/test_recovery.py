from __future__ import annotations

import torch

from osteotwin.recovery.mechanobiology import tissue_fate
from osteotwin.recovery.phenotype import FATE_BONE, FATE_CARTILAGE, FATE_FIBROUS, FATE_RESORPTION
from osteotwin.recovery.state import bone_volume_fraction, initial_state
from osteotwin.recovery.timeline import AdaptiveTwin
from osteotwin.rounds.actions import control_vector, encode


def test_lacroix_prendergast_thresholds() -> None:
    gamma = torch.tensor([0.01, 0.01, 0.05, 0.20])
    velocity = torch.tensor([1.0, 5.0, 1.0, 1.0])
    fate = tissue_fate(gamma, velocity)
    assert fate.tolist() == [FATE_BONE, FATE_CARTILAGE, FATE_FIBROUS, FATE_RESORPTION]


def test_twin_rollout_shapes_and_simplex() -> None:
    state = initial_state(6, torch.tensor([0.5, 0.4, 0.0, 0.1]), 0)
    twin = AdaptiveTwin(use_residual=True)
    controls = control_vector(encode(1, 0, 1)).view(1, 3).repeat(20, 1)
    trajectory, _ = twin.rollout(state, controls)
    assert len(trajectory) == 20
    final = trajectory[-1].fractions
    assert torch.allclose(final.sum(dim=1), torch.ones(6), atol=1e-5)


def test_low_strain_drives_bone_formation() -> None:
    state = initial_state(6, torch.tensor([0.5, 0.4, 0.0, 0.1]), 0)
    twin = AdaptiveTwin(use_residual=False)
    controls = control_vector(encode(1, 0, 1)).view(1, 3).repeat(30, 1)
    trajectory, _ = twin.rollout(state, controls)
    assert float(bone_volume_fraction(trajectory[-1])) > float(bone_volume_fraction(state))


def test_twin_step_is_deterministic() -> None:
    covariates = torch.tensor([0.5, 0.4, 0.0, 0.1])
    twin = AdaptiveTwin(use_residual=False)
    controls = control_vector(encode(2, 1, 1)).view(1, 3).repeat(10, 1)
    first, _ = twin.rollout(initial_state(6, covariates, 3), controls)
    second, _ = twin.rollout(initial_state(6, covariates, 3), controls)
    assert torch.equal(first[-1].fractions, second[-1].fractions)
