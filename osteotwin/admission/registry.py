from __future__ import annotations

import torch

from osteotwin.chart import TraumaCase

COVARIATE_DIM = 4
AO_TYPES = 4
ANATOMICAL_SITES = 4
TIER_COUNT = 4
DEFAULT_COHORT = 518
DEFAULT_SPLIT = (350, 60, 108)
TRAJECTORY_HORIZON = 12


def _covariates(generator: torch.Generator) -> torch.Tensor:
    age = torch.rand((), generator=generator) * 0.6 + 0.2
    bmi = torch.rand((), generator=generator) * 0.5 + 0.25
    bmd = torch.rand((), generator=generator) * 0.8 - 0.4
    charlson = torch.rand((), generator=generator) * 0.5
    return torch.stack([age, bmi, bmd, charlson])


def _tier_from_complexity(ao_type: int, charlson: float) -> int:
    score = ao_type + (1 if charlson > 0.3 else 0)
    return min(score, TIER_COUNT - 1)


def synthesize_case(seed: int, action_count: int) -> TraumaCase:
    generator = torch.Generator().manual_seed(seed)
    covariates = _covariates(generator)
    ao_type = int(torch.randint(0, AO_TYPES, (), generator=generator))
    site = int(torch.randint(0, ANATOMICAL_SITES, (), generator=generator))
    clinician_action = int(torch.randint(0, action_count, (), generator=generator))
    behaviour_actions = torch.randint(0, action_count, (TRAJECTORY_HORIZON,), generator=generator)
    behaviour_rewards = torch.randn(TRAJECTORY_HORIZON, generator=generator) * 0.2 + 0.5
    outcome = float((behaviour_rewards.mean() - 0.05 * ao_type).clamp(0.0, 1.0))
    tier = _tier_from_complexity(ao_type, float(covariates[3]))
    return TraumaCase(
        covariates=covariates,
        ao_type=ao_type,
        site=site,
        clinician_action=clinician_action,
        behaviour_actions=behaviour_actions,
        behaviour_rewards=behaviour_rewards,
        outcome=outcome,
        tier=tier,
    )


def synthesize_cohort(seed: int, action_count: int, size: int = DEFAULT_COHORT) -> list[TraumaCase]:
    return [synthesize_case(seed + index, action_count) for index in range(size)]


def cohort_splits(
    cohort: list[TraumaCase],
    split: tuple[int, int, int] = DEFAULT_SPLIT,
) -> tuple[list[TraumaCase], list[TraumaCase], list[TraumaCase]]:
    train, val, test = split
    if train + val + test > len(cohort):
        raise ValueError("split exceeds cohort size")
    first = cohort[:train]
    second = cohort[train : train + val]
    third = cohort[train + val : train + val + test]
    return first, second, third
