from __future__ import annotations

import torch

from osteotwin.admission.densitometry import modulus_from_density, poisson_ratio
from osteotwin.chart import FieldReference, MeshBundle

REFERENCE_AXIAL_STRAIN = -0.004


def _lattice_nodes(shape: tuple[int, int, int], spacing: float) -> torch.Tensor:
    axes = [torch.arange(n, dtype=torch.float64) * spacing for n in shape]
    grid = torch.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    return torch.stack([axis.reshape(-1) for axis in grid], dim=1).to(torch.float32)


def _lattice_edges(shape: tuple[int, int, int]) -> torch.Tensor:
    nx, ny, nz = shape

    def linear(i: int, j: int, k: int) -> int:
        return (i * ny + j) * nz + k

    pairs: list[tuple[int, int]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                here = linear(i, j, k)
                if i + 1 < nx:
                    pairs.append((here, linear(i + 1, j, k)))
                if j + 1 < ny:
                    pairs.append((here, linear(i, j + 1, k)))
                if k + 1 < nz:
                    pairs.append((here, linear(i, j, k + 1)))
    forward = torch.tensor(pairs, dtype=torch.long).t()
    backward = torch.stack([forward[1], forward[0]], dim=0)
    return torch.cat([forward, backward], dim=1)


def _radial_density(
    nodes: torch.Tensor, shape: tuple[int, int, int], spacing: float, generator: torch.Generator
) -> torch.Tensor:
    centre = torch.tensor([(shape[0] - 1) * spacing / 2.0, (shape[1] - 1) * spacing / 2.0])
    radial = torch.linalg.norm(nodes[:, :2] - centre, dim=1)
    extent = float(radial.max().clamp_min(1e-6))
    shell = (radial / extent).pow(2.0)
    density = 0.4 + 1.5 * shell
    jitter = 0.02 * torch.randn(density.shape, generator=generator)
    return (density + jitter).clamp_min(0.05)


def synthesize_mesh(
    seed: int,
    shape: tuple[int, int, int] = (4, 4, 6),
    spacing: float = 4.0,
    load_magnitude: float = 600.0,
    heterogeneous: bool = True,
) -> tuple[MeshBundle, FieldReference]:
    generator = torch.Generator().manual_seed(seed)
    nodes = _lattice_nodes(shape, spacing)
    edges = _lattice_edges(shape)
    density = _radial_density(nodes, shape, spacing, generator)
    youngs = modulus_from_density(density, heterogeneous=heterogeneous)
    poisson = poisson_ratio(density)

    top = float(nodes[:, 2].max())
    bottom = float(nodes[:, 2].min())
    fixed_mask = nodes[:, 2] <= bottom + 1e-6
    loaded_mask = nodes[:, 2] >= top - 1e-6

    traction = torch.zeros_like(nodes)
    count = int(loaded_mask.sum().clamp_min(1))
    traction[loaded_mask, 2] = -load_magnitude / count
    body_force = torch.zeros_like(nodes)

    mesh = MeshBundle(
        nodes=nodes,
        edges=edges,
        density=density,
        youngs=youngs,
        poisson=poisson,
        fixed_mask=fixed_mask,
        traction=traction,
        body_force=body_force,
    )

    lateral = -float(poisson.mean()) * REFERENCE_AXIAL_STRAIN
    gradient = torch.tensor([lateral, lateral, REFERENCE_AXIAL_STRAIN])
    displacement = (nodes - nodes.mean(dim=0, keepdim=True)) * gradient
    strain = torch.zeros(nodes.shape[0], 6)
    strain[:, 0] = lateral
    strain[:, 1] = lateral
    strain[:, 2] = REFERENCE_AXIAL_STRAIN
    reference = FieldReference(
        displacement=displacement, stress=torch.zeros_like(strain), strain=strain
    )
    return mesh, reference


def patient_cohort(
    seed: int,
    count: int,
    shape: tuple[int, int, int] = (4, 4, 6),
    spacing: float = 4.0,
    heterogeneous: bool = True,
) -> list[tuple[MeshBundle, FieldReference]]:
    bundles: list[tuple[MeshBundle, FieldReference]] = []
    for index in range(count):
        bundles.append(
            synthesize_mesh(seed + index, shape=shape, spacing=spacing, heterogeneous=heterogeneous)
        )
    return bundles
