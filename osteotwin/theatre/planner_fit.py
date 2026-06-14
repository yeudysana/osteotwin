from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.optim import Adam

from osteotwin.admission.registry import cohort_splits, synthesize_cohort
from osteotwin.config import ExperimentConfig
from osteotwin.recovery.phenotype import BONE
from osteotwin.recovery.state import STATE_VECTOR_DIM, flatten_state, initial_state
from osteotwin.recovery.timeline import AdaptiveTwin
from osteotwin.rounds.actions import ACTION_COUNT, control_vector
from osteotwin.rounds.critic import SafeQNetwork, conservative_loss
from osteotwin.rounds.reward import healing_reward
from osteotwin.rounds.safety import IMPLANT_GAIN
from osteotwin.theatre.seeding import set_seed

TARGET_UPDATE_INTERVAL = 100


@dataclass
class Replay:
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor


@dataclass
class PlannerResult:
    model: SafeQNetwork
    history: list[float]
    final_loss: float


def build_replay(config: ExperimentConfig) -> Replay:
    cohort = synthesize_cohort(config.data.seed, ACTION_COUNT, config.data.cohort_size)
    train, _, _ = cohort_splits(
        cohort,
        (config.data.train_split, config.data.val_split, config.data.test_split),
    )
    twin = AdaptiveTwin(mech_rate=config.train.mech_rate, use_residual=False)
    device = torch.device("cpu")
    states: list[torch.Tensor] = []
    actions: list[int] = []
    rewards: list[float] = []
    next_states: list[torch.Tensor] = []
    zero = torch.zeros(())
    for case in train:
        state = initial_state(config.data.callus_elements, case.covariates, config.data.seed)
        hidden = twin.initial_hidden(device)
        for step in range(case.behaviour_actions.shape[0]):
            action = int(case.behaviour_actions[step])
            current = flatten_state(state)
            with torch.no_grad():
                advanced, hidden = twin.step(state, control_vector(action), hidden)
            delta = advanced.fractions[:, BONE].mean() - state.fractions[:, BONE].mean()
            peak = advanced.strain.max()
            reward = healing_reward(delta, zero, peak, IMPLANT_GAIN * peak)
            states.append(current)
            actions.append(action)
            rewards.append(float(reward))
            next_states.append(flatten_state(advanced))
            state = advanced
    return Replay(
        states=torch.stack(states, dim=0),
        actions=torch.tensor(actions, dtype=torch.long),
        rewards=torch.tensor(rewards, dtype=torch.float32),
        next_states=torch.stack(next_states, dim=0),
    )


def fit_planner(config: ExperimentConfig) -> PlannerResult:
    set_seed(config.data.seed)
    replay = build_replay(config)
    online = SafeQNetwork(STATE_VECTOR_DIM, ACTION_COUNT)
    target = SafeQNetwork(STATE_VECTOR_DIM, ACTION_COUNT)
    target.load_state_dict(online.state_dict())
    optimizer = Adam(online.parameters(), lr=config.train.planner_lr)

    count = replay.states.shape[0]
    batch_size = min(64, count)
    generator = torch.Generator().manual_seed(config.data.seed)
    history: list[float] = []
    for step in range(config.train.planner_updates):
        index = torch.randint(0, count, (batch_size,), generator=generator)
        q_values = online(replay.states[index])
        q_taken = q_values.gather(1, replay.actions[index].view(-1, 1)).squeeze(1)
        with torch.no_grad():
            bootstrap = target(replay.next_states[index]).max(dim=1).values
            td_target = replay.rewards[index] + config.train.gamma * bootstrap
        loss = conservative_loss(
            q_values,
            replay.actions[index],
            q_taken,
            td_target,
            alpha=config.train.cql_alpha,
            use_conservatism=config.model.use_cql_conservatism,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % TARGET_UPDATE_INTERVAL == 0:
            target.load_state_dict(online.state_dict())
        history.append(float(loss.detach()))

    return PlannerResult(model=online, history=history, final_loss=history[-1] if history else 0.0)
