from __future__ import annotations

import torch

WEIGHT_BEARING_LEVELS = 5
FIXATION_MODES = 3
MONITORING_CADENCES = 3
ACTION_COUNT = WEIGHT_BEARING_LEVELS * FIXATION_MODES * MONITORING_CADENCES

WEIGHT_BEARING_FACTORS = (0.15, 0.40, 0.65, 0.90, 1.20)
FIXATION_FACTORS = (1.00, 1.15, 1.40)
MONITORING_FACTORS = (1.00, 0.66, 0.33)


def encode(weight_bearing: int, fixation: int, monitoring: int) -> int:
    return (weight_bearing * FIXATION_MODES + fixation) * MONITORING_CADENCES + monitoring


def decode(action: int) -> tuple[int, int, int]:
    monitoring = action % MONITORING_CADENCES
    fixation = (action // MONITORING_CADENCES) % FIXATION_MODES
    weight_bearing = action // (MONITORING_CADENCES * FIXATION_MODES)
    return weight_bearing, fixation, monitoring


def control_vector(action: int) -> torch.Tensor:
    weight_bearing, fixation, monitoring = decode(action)
    return torch.tensor(
        [
            WEIGHT_BEARING_FACTORS[weight_bearing],
            FIXATION_FACTORS[fixation],
            MONITORING_FACTORS[monitoring],
        ]
    )


def all_controls() -> torch.Tensor:
    return torch.stack([control_vector(action) for action in range(ACTION_COUNT)], dim=0)
