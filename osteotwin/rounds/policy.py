from __future__ import annotations

import torch


def greedy_safe_action(q_values: torch.Tensor, safe_mask: torch.Tensor) -> int:
    if bool(safe_mask.any()):
        masked = q_values.masked_fill(~safe_mask, float("-inf"))
        return int(masked.argmax())
    return 0


def safe_policy(q_values: torch.Tensor, safe_mask: torch.Tensor) -> torch.Tensor:
    masked = q_values.masked_fill(~safe_mask, float("-inf"))
    if not bool(safe_mask.any()):
        fallback = torch.zeros_like(q_values)
        fallback[0] = 1.0
        return fallback
    return torch.softmax(masked, dim=-1)
