from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from osteotwin.instruments import stacked_mlp


@dataclass
class SurrogateOutput:
    displacement: torch.Tensor
    strain: torch.Tensor
    stress: torch.Tensor
    residual: torch.Tensor
    coords: torch.Tensor


class Readout(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.mlp = stacked_mlp([latent_dim, latent_dim, 3])

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.mlp(hidden)
