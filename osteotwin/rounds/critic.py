from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn

from osteotwin.instruments import stacked_mlp

DEFAULT_ALPHA = 5.0


class SafeQNetwork(nn.Module):
    def __init__(self, state_dim: int, action_count: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = stacked_mlp([state_dim, hidden, hidden, action_count])

    def forward(self, state_vector: torch.Tensor) -> torch.Tensor:
        return self.net(state_vector)


def conservative_loss(
    q_values: torch.Tensor,
    behaviour_action: torch.Tensor,
    q_taken: torch.Tensor,
    td_target: torch.Tensor,
    alpha: float = DEFAULT_ALPHA,
    use_conservatism: bool = True,
) -> torch.Tensor:
    bellman = 0.5 * functional.mse_loss(q_taken, td_target)
    if not use_conservatism:
        return bellman
    log_sum = torch.logsumexp(q_values, dim=-1)
    behaviour_value = q_values.gather(-1, behaviour_action.view(-1, 1)).squeeze(-1)
    conservative = (log_sum - behaviour_value).mean()
    return alpha * conservative + bellman
