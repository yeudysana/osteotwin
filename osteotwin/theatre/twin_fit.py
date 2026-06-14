from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch.optim import Adam

from osteotwin.admission.registry import COVARIATE_DIM
from osteotwin.config import ExperimentConfig
from osteotwin.recovery.phenotype import PHENOTYPE_COUNT
from osteotwin.recovery.state import initial_state
from osteotwin.recovery.timeline import AdaptiveTwin
from osteotwin.rounds.actions import control_vector, encode
from osteotwin.theatre.seeding import set_seed


@dataclass
class TwinResult:
    model: AdaptiveTwin
    history: list[float]
    final_loss: float


def healing_schedule(num_elements: int, horizon: int) -> torch.Tensor:
    days = torch.linspace(0.0, 1.0, horizon).view(horizon, 1)
    hematoma = torch.exp(-6.0 * days)
    granulation = 4.0 * days * torch.exp(-4.0 * days)
    fibrous = torch.exp(-(((days - 0.3) / 0.18) ** 2))
    cartilage = torch.exp(-(((days - 0.5) / 0.18) ** 2))
    bone = torch.sigmoid((days - 0.6) / 0.08)
    stacked = torch.cat([hematoma, granulation, fibrous, cartilage, bone], dim=1)
    normalized = stacked / stacked.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return normalized.view(horizon, 1, PHENOTYPE_COUNT).expand(
        horizon, num_elements, PHENOTYPE_COUNT
    )


def fit_twin(config: ExperimentConfig) -> TwinResult:
    set_seed(config.data.seed)
    covariates = torch.tensor([0.5, 0.4, 0.0, 0.1][:COVARIATE_DIM])
    state = initial_state(config.data.callus_elements, covariates, config.data.seed)
    target = healing_schedule(config.data.callus_elements, config.train.horizon)
    action = encode(2, 0, 1)
    controls = control_vector(action).view(1, 3).repeat(config.train.horizon, 1)

    twin = AdaptiveTwin(mech_rate=config.train.mech_rate, use_residual=config.model.use_twin)
    optimizer = Adam(twin.parameters(), lr=config.train.lr)

    history: list[float] = []
    for _ in range(config.train.epochs):
        trajectory, _ = twin.rollout(state, controls)
        prediction = torch.stack([step.fractions for step in trajectory], dim=0)
        loss = functional.mse_loss(prediction, target)
        if config.model.use_twin:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        history.append(float(loss.detach()))

    return TwinResult(model=twin, history=history, final_loss=history[-1] if history else 0.0)
