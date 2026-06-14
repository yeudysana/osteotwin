from __future__ import annotations

import torch

from osteotwin.chart import CallusState
from osteotwin.recovery.timeline import AdaptiveTwin
from osteotwin.rounds.reward import IMPLANT_YIELD, STRAIN_THRESHOLD

IMPLANT_GAIN = 9.0


def lookahead(
    twin: AdaptiveTwin,
    state: CallusState,
    controls: torch.Tensor,
    hidden: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    peak_strain = torch.zeros(controls.shape[0])
    implant_stress = torch.zeros(controls.shape[0])
    for index in range(controls.shape[0]):
        with torch.no_grad():
            advanced, _ = twin.step(state, controls[index], hidden)
        strain = advanced.strain.max()
        peak_strain[index] = strain
        implant_stress[index] = IMPLANT_GAIN * strain
    return peak_strain, implant_stress


def safe_action_mask(
    twin: AdaptiveTwin,
    state: CallusState,
    controls: torch.Tensor,
    hidden: torch.Tensor,
    strain_threshold: float = STRAIN_THRESHOLD,
    implant_yield: float = IMPLANT_YIELD,
) -> torch.Tensor:
    peak_strain, implant_stress = lookahead(twin, state, controls, hidden)
    return (peak_strain < strain_threshold) & (implant_stress < implant_yield)
