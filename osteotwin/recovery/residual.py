from __future__ import annotations

import torch
from torch import nn


class GruResidual(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden: int = 256, layers: int = 2) -> None:
        super().__init__()
        self.hidden = hidden
        self.layers = layers
        self.gru = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, output_dim)

    def initial_hidden(self, device: torch.device) -> torch.Tensor:
        return torch.zeros(self.layers, 1, self.hidden, device=device)

    def forward(
        self, step_input: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sequence = step_input.view(1, 1, -1)
        output, next_hidden = self.gru(sequence, hidden)
        delta = self.head(output.view(-1))
        return delta, next_hidden
