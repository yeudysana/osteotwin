from __future__ import annotations

import torch

from osteotwin.recovery.state import initial_state
from osteotwin.recovery.timeline import AdaptiveTwin
from osteotwin.rounds.actions import ACTION_COUNT, all_controls, decode, encode
from osteotwin.rounds.critic import conservative_loss
from osteotwin.rounds.policy import greedy_safe_action
from osteotwin.rounds.reward import healing_reward
from osteotwin.rounds.safety import safe_action_mask


def test_action_grid_round_trips() -> None:
    assert ACTION_COUNT == 45
    for action in range(ACTION_COUNT):
        weight, fixation, monitoring = decode(action)
        assert encode(weight, fixation, monitoring) == action


def test_selected_action_is_inside_safe_set() -> None:
    twin = AdaptiveTwin(use_residual=False)
    state = initial_state(6, torch.tensor([0.5, 0.4, 0.0, 0.1]), 0)
    hidden = twin.initial_hidden(torch.device("cpu"))
    controls = all_controls()
    mask = safe_action_mask(twin, state, controls, hidden)
    torch.manual_seed(0)
    q_values = torch.randn(ACTION_COUNT)
    action = greedy_safe_action(q_values, mask)
    if bool(mask.any()):
        assert bool(mask[action])


def test_reward_penalises_excess_strain() -> None:
    safe = healing_reward(
        torch.tensor(0.1), torch.tensor(0.0), torch.tensor(0.05), torch.tensor(0.4)
    )
    unsafe = healing_reward(
        torch.tensor(0.1), torch.tensor(0.0), torch.tensor(0.30), torch.tensor(0.4)
    )
    assert float(safe) > float(unsafe)


def test_conservatism_raises_loss() -> None:
    q_values = torch.zeros(4, ACTION_COUNT)
    behaviour = torch.zeros(4, dtype=torch.long)
    q_taken = torch.zeros(4)
    target = torch.zeros(4)
    conservative = conservative_loss(q_values, behaviour, q_taken, target, alpha=5.0)
    plain = conservative_loss(q_values, behaviour, q_taken, target, use_conservatism=False)
    assert float(conservative) > float(plain)
