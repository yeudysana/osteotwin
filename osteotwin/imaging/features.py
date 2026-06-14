from __future__ import annotations

import torch

from osteotwin.chart import MeshBundle

NODE_FEATURE_DIM = 10
EDGE_FEATURE_DIM = 4


def node_features(mesh: MeshBundle, coords: torch.Tensor) -> torch.Tensor:
    fixed = mesh.fixed_mask.to(coords.dtype).view(-1, 1)
    scalars = torch.stack(
        [mesh.youngs * 1e-3, mesh.poisson, mesh.density],
        dim=1,
    )
    return torch.cat([coords, scalars, fixed, mesh.traction * 1e-3], dim=1)


def edge_features(mesh: MeshBundle, coords: torch.Tensor) -> torch.Tensor:
    source = mesh.edges[0]
    target = mesh.edges[1]
    relative = coords[target] - coords[source]
    distance = torch.linalg.norm(relative, dim=1, keepdim=True)
    return torch.cat([relative, distance], dim=1)
