from __future__ import annotations

import torch
from torch import nn

from osteotwin.instruments import stacked_mlp


class GraphEncoder(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.node_mlp = stacked_mlp([node_dim, latent_dim, latent_dim])
        self.edge_mlp = stacked_mlp([edge_dim, latent_dim, latent_dim])

    def forward(
        self, node_features: torch.Tensor, edge_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.node_mlp(node_features), self.edge_mlp(edge_features)
