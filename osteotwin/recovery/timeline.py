from __future__ import annotations

import torch
from torch import nn

from osteotwin.chart import CallusState
from osteotwin.recovery.mechanobiology import VELOCITY_THRESHOLD, mechanistic_update
from osteotwin.recovery.phenotype import BONE, PHENOTYPE_COUNT
from osteotwin.recovery.residual import GruResidual
from osteotwin.recovery.state import STATE_VECTOR_DIM, flatten_state

CONTROL_DIM = 3
DEFAULT_HORIZON = 84
DEFAULT_MECH_RATE = 0.12


class AdaptiveTwin(nn.Module):
    def __init__(self, mech_rate: float = DEFAULT_MECH_RATE, use_residual: bool = True) -> None:
        super().__init__()
        self.mech_rate = mech_rate
        self.use_residual = use_residual
        self.residual = GruResidual(STATE_VECTOR_DIM + CONTROL_DIM, PHENOTYPE_COUNT + 2)

    def initial_hidden(self, device: torch.device) -> torch.Tensor:
        return self.residual.initial_hidden(device)

    def step(
        self, state: CallusState, control: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[CallusState, torch.Tensor]:
        stiffening = 1.0 - 0.6 * state.fractions[:, BONE]
        modulated = (state.strain * control[0] * control[1] * stiffening).clamp_min(0.0)
        velocity = 0.5 * VELOCITY_THRESHOLD * modulated / (state.vascularity + 0.1)
        fractions = mechanistic_update(state.fractions, modulated, velocity, self.mech_rate)

        vascularity_delta = state.vascularity.new_zeros(())
        strain_delta = state.strain.new_zeros(())
        if self.use_residual:
            step_input = torch.cat([flatten_state(state), control])
            delta, hidden = self.residual(step_input, hidden)
            fractions = (
                fractions + 0.05 * torch.tanh(delta[:PHENOTYPE_COUNT]).view(1, -1)
            ).clamp_min(0.0)
            fractions = fractions / fractions.sum(dim=1, keepdim=True).clamp_min(1e-8)
            vascularity_delta = 0.05 * torch.tanh(delta[PHENOTYPE_COUNT])
            strain_delta = 0.02 * torch.tanh(delta[PHENOTYPE_COUNT + 1])

        vascularity = (
            state.vascularity + 0.03 * (1.0 - state.vascularity) + vascularity_delta
        ).clamp(0.0, 1.0)
        new_strain = (modulated * (1.0 - 0.5 * fractions[:, BONE]) + strain_delta).clamp_min(1e-4)
        new_state = CallusState(
            fractions=fractions,
            strain=new_strain,
            geometry=state.geometry,
            vascularity=vascularity,
            covariates=state.covariates,
        )
        return new_state, hidden

    def rollout(
        self,
        state: CallusState,
        controls: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[list[CallusState], torch.Tensor]:
        if hidden is None:
            hidden = self.initial_hidden(state.strain.device)
        trajectory: list[CallusState] = []
        for index in range(controls.shape[0]):
            state, hidden = self.step(state, controls[index], hidden)
            trajectory.append(state)
        return trajectory, hidden
