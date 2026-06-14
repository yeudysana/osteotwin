from __future__ import annotations

import torch

from osteotwin.chart import MeshBundle

ACTIVITY_COUNT = 9
ACTIVITY_NAMES = (
    "level_walk",
    "stair_up",
    "stair_down",
    "sit_to_stand",
    "stand_to_sit",
    "single_leg",
    "knee_bend",
    "cross_leg",
    "jog",
)
ACTIVITY_BODY_WEIGHT_FACTOR = (
    2.4,
    3.1,
    3.5,
    2.6,
    2.2,
    2.9,
    1.8,
    2.1,
    4.0,
)
BODY_WEIGHT_NEWTON = 750.0


def adl_force_set(seed: int, subjects: int = 10) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    factors = torch.tensor(ACTIVITY_BODY_WEIGHT_FACTOR).view(1, ACTIVITY_COUNT, 1)
    direction = torch.tensor([0.1, 0.05, -1.0])
    direction = direction / torch.linalg.norm(direction)
    base = factors * BODY_WEIGHT_NEWTON * direction.view(1, 1, 3)
    variation = 1.0 + 0.08 * torch.randn((subjects, ACTIVITY_COUNT, 1), generator=generator)
    return base * variation


def apply_traction(mesh: MeshBundle, force: torch.Tensor) -> MeshBundle:
    loaded = mesh.traction.norm(dim=1) > 0
    count = int(loaded.sum().clamp_min(1))
    traction = torch.zeros_like(mesh.traction)
    traction[loaded] = force.view(1, 3) / count
    return MeshBundle(
        nodes=mesh.nodes,
        edges=mesh.edges,
        density=mesh.density,
        youngs=mesh.youngs,
        poisson=mesh.poisson,
        fixed_mask=mesh.fixed_mask,
        traction=traction,
        body_force=mesh.body_force,
    )
