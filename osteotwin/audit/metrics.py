from __future__ import annotations

import torch


def r_squared(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    residual = ((prediction - target) ** 2).sum()
    total = ((target - target.mean()) ** 2).sum().clamp_min(1e-12)
    return 1.0 - residual / total


def relative_l2(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    numerator = torch.linalg.norm(prediction - target)
    denominator = torch.linalg.norm(target).clamp_min(1e-12)
    return 100.0 * numerator / denominator


def within_tolerance(
    prediction: torch.Tensor, target: torch.Tensor, tolerance: float = 1.0
) -> torch.Tensor:
    error = torch.linalg.norm(prediction - target, dim=1)
    return 100.0 * (error < tolerance).to(torch.float32).mean()


def concordance(model_actions: torch.Tensor, clinician_actions: torch.Tensor) -> torch.Tensor:
    return 100.0 * (model_actions == clinician_actions).to(torch.float32).mean()


def violation_rate(violations: torch.Tensor) -> torch.Tensor:
    return 100.0 * violations.to(torch.float32).mean()


def weighted_importance_sampling(
    rewards: torch.Tensor,
    policy_probabilities: torch.Tensor,
    behaviour_probabilities: torch.Tensor,
) -> torch.Tensor:
    weights = policy_probabilities / behaviour_probabilities.clamp_min(1e-8)
    normalized = weights / weights.sum().clamp_min(1e-8)
    return (normalized * rewards).sum()


def cohen_kappa(first: torch.Tensor, second: torch.Tensor, num_classes: int) -> torch.Tensor:
    confusion = torch.zeros(num_classes, num_classes)
    for left, right in zip(first.tolist(), second.tolist(), strict=False):
        confusion[int(left), int(right)] += 1.0
    total = confusion.sum().clamp_min(1e-8)
    observed = confusion.diagonal().sum() / total
    row = confusion.sum(dim=1) / total
    column = confusion.sum(dim=0) / total
    expected = (row * column).sum()
    return (observed - expected) / (1.0 - expected).clamp_min(1e-8)
