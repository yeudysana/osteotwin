from __future__ import annotations

from osteotwin.config import ExperimentConfig
from osteotwin.console import main
from osteotwin.theatre.planner_fit import fit_planner
from osteotwin.theatre.surrogate_fit import fit_surrogate
from osteotwin.theatre.twin_fit import fit_twin


def test_surrogate_training_reduces_loss(smoke_config: ExperimentConfig) -> None:
    result = fit_surrogate(smoke_config)
    assert len(result.history) == smoke_config.train.epochs
    assert result.history[-1] <= result.history[0] + 1e-6


def test_twin_training_runs(smoke_config: ExperimentConfig) -> None:
    result = fit_twin(smoke_config)
    assert len(result.history) == smoke_config.train.epochs
    assert result.final_loss >= 0.0


def test_planner_training_runs(smoke_config: ExperimentConfig) -> None:
    result = fit_planner(smoke_config)
    assert len(result.history) == smoke_config.train.planner_updates


def test_cli_evaluate_runs(smoke_path: str) -> None:
    assert main(["evaluate", "--config", smoke_path]) == 0


def test_cli_simulate_runs(smoke_path: str) -> None:
    assert main(["simulate", "--config", smoke_path]) == 0
