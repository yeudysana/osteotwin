from __future__ import annotations

import torch

from osteotwin.imaging.elasticity import isotropic_stress, octahedral_shear, small_strain


def test_rigid_translation_gives_zero_strain() -> None:
    coords = torch.randn(8, 3, requires_grad=True)
    translation = torch.tensor([0.3, -0.2, 0.5])
    displacement = coords * 0.0 + translation
    strain = small_strain(displacement, coords)
    assert torch.allclose(strain, torch.zeros_like(strain), atol=1e-6)


def test_affine_field_has_constant_symmetric_strain() -> None:
    coords = torch.randn(8, 3, requires_grad=True)
    gradient = torch.tensor([[0.01, 0.0, 0.0], [0.0, -0.02, 0.0], [0.0, 0.0, 0.03]])
    displacement = coords @ gradient.t()
    strain = small_strain(displacement, coords)
    expected = torch.zeros(8, 3, 3)
    expected[:, 0, 0] = 0.01
    expected[:, 1, 1] = -0.02
    expected[:, 2, 2] = 0.03
    assert torch.allclose(strain, expected, atol=1e-5)


def test_hydrostatic_strain_has_zero_octahedral_shear() -> None:
    strain = torch.eye(3).unsqueeze(0).repeat(4, 1, 1) * 0.01
    shear = octahedral_shear(strain)
    assert torch.allclose(shear, torch.zeros(4), atol=1e-5)


def test_isotropic_stress_matches_hooke() -> None:
    strain = torch.zeros(1, 3, 3)
    strain[0, 0, 0] = 0.001
    youngs = torch.tensor([1000.0])
    poisson = torch.tensor([0.3])
    stress = isotropic_stress(strain, youngs, poisson)
    lam = 1000.0 * 0.3 / (1.3 * 0.4)
    mu = 1000.0 / 2.6
    expected = lam * 0.001 + 2.0 * mu * 0.001
    assert torch.allclose(stress[0, 0, 0], torch.tensor(expected), atol=1e-4)
