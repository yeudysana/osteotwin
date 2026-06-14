from __future__ import annotations

import torch


def _grad(output: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    result = torch.autograd.grad(
        output, inputs, create_graph=True, retain_graph=True, allow_unused=False
    )[0]
    if result is None:
        raise RuntimeError("gradient did not reach the coordinate field")
    return result


def displacement_gradient(displacement: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    rows = [_grad(displacement[:, i].sum(), coords) for i in range(3)]
    return torch.stack(rows, dim=1)


def small_strain(displacement: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    jacobian = displacement_gradient(displacement, coords)
    return 0.5 * (jacobian + jacobian.transpose(1, 2))


def lame_parameters(
    youngs: torch.Tensor, poisson: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    lam = youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = youngs / (2.0 * (1.0 + poisson))
    return lam, mu


def isotropic_stress(
    strain: torch.Tensor, youngs: torch.Tensor, poisson: torch.Tensor
) -> torch.Tensor:
    lam, mu = lame_parameters(youngs, poisson)
    identity = torch.eye(3, dtype=strain.dtype, device=strain.device)
    trace = strain.diagonal(dim1=1, dim2=2).sum(dim=1)
    volumetric = lam.view(-1, 1, 1) * trace.view(-1, 1, 1) * identity.view(1, 3, 3)
    deviatoric = 2.0 * mu.view(-1, 1, 1) * strain
    return volumetric + deviatoric


def stress_divergence(stress: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    columns = []
    for i in range(3):
        accumulator = torch.zeros(stress.shape[0], dtype=stress.dtype, device=stress.device)
        for j in range(3):
            gradient = _grad(stress[:, i, j].sum(), coords)
            accumulator = accumulator + gradient[:, j]
        columns.append(accumulator)
    return torch.stack(columns, dim=1)


def navier_cauchy_residual(
    stress: torch.Tensor, coords: torch.Tensor, body_force: torch.Tensor
) -> torch.Tensor:
    return stress_divergence(stress, coords) + body_force


def octahedral_shear(strain: torch.Tensor) -> torch.Tensor:
    principal = torch.linalg.eigvalsh(strain)
    first = principal[:, 0] - principal[:, 1]
    second = principal[:, 1] - principal[:, 2]
    third = principal[:, 2] - principal[:, 0]
    return (2.0 / 3.0) * torch.sqrt(first.pow(2) + second.pow(2) + third.pow(2) + 1e-12)


def to_voigt(strain: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            strain[:, 0, 0],
            strain[:, 1, 1],
            strain[:, 2, 2],
            strain[:, 1, 2],
            strain[:, 0, 2],
            strain[:, 0, 1],
        ],
        dim=1,
    )
