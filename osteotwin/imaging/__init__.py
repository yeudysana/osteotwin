from __future__ import annotations

from torch import nn

from osteotwin.chart import MeshBundle
from osteotwin.imaging.elasticity import isotropic_stress, navier_cauchy_residual, small_strain
from osteotwin.imaging.encoder import GraphEncoder
from osteotwin.imaging.features import (
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    edge_features,
    node_features,
)
from osteotwin.imaging.objective import LossTerms, surrogate_loss
from osteotwin.imaging.readout import Readout, SurrogateOutput
from osteotwin.imaging.relay import Processor

DEFAULT_LATENT_DIM = 128
DEFAULT_ROUNDS = 6


class Surrogate(nn.Module):
    def __init__(self, latent_dim: int = DEFAULT_LATENT_DIM, rounds: int = DEFAULT_ROUNDS) -> None:
        super().__init__()
        self.encoder = GraphEncoder(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, latent_dim)
        self.processor = Processor(latent_dim, rounds)
        self.readout = Readout(latent_dim)

    def forward(self, mesh: MeshBundle) -> SurrogateOutput:
        coords = mesh.nodes.detach().clone().requires_grad_(True)
        encoded_nodes, encoded_edges = self.encoder(
            node_features(mesh, coords), edge_features(mesh, coords)
        )
        hidden = self.processor(encoded_nodes, encoded_edges, mesh.edges, mesh.num_nodes)
        displacement = self.readout(hidden)
        strain = small_strain(displacement, coords)
        stress = isotropic_stress(strain, mesh.youngs, mesh.poisson)
        residual = navier_cauchy_residual(stress, coords, mesh.body_force)
        return SurrogateOutput(
            displacement=displacement,
            strain=strain,
            stress=stress,
            residual=residual,
            coords=coords,
        )


__all__ = [
    "Surrogate",
    "SurrogateOutput",
    "LossTerms",
    "surrogate_loss",
    "small_strain",
    "isotropic_stress",
    "navier_cauchy_residual",
]
