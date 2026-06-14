from __future__ import annotations

import torch
from torch import nn

from osteotwin.instruments import segment_sum, stacked_mlp


class MessageRound(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.message = stacked_mlp([3 * latent_dim, latent_dim, latent_dim])
        self.update = stacked_mlp([2 * latent_dim, latent_dim, latent_dim])

    def forward(
        self,
        hidden: torch.Tensor,
        edge_attr: torch.Tensor,
        edges: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        source = edges[0]
        target = edges[1]
        signal = torch.cat([hidden[source], hidden[target], edge_attr], dim=1)
        message = self.message(signal)
        aggregate = segment_sum(message, target, num_nodes)
        update = self.update(torch.cat([hidden, aggregate], dim=1))
        return hidden + update


class Processor(nn.Module):
    def __init__(self, latent_dim: int, rounds: int) -> None:
        super().__init__()
        self.rounds = nn.ModuleList([MessageRound(latent_dim) for _ in range(rounds)])

    def forward(
        self,
        hidden: torch.Tensor,
        edge_attr: torch.Tensor,
        edges: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        for layer in self.rounds:
            hidden = layer(hidden, edge_attr, edges, num_nodes)
        return hidden
