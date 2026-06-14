from __future__ import annotations

import logging
import sys
from pathlib import Path

import simple_parsing
import torch

from osteotwin.admission.meshing import synthesize_mesh
from osteotwin.audit.metrics import concordance, r_squared
from osteotwin.config import ExperimentConfig
from osteotwin.recovery.phenotype import BONE
from osteotwin.recovery.state import flatten_state, initial_state
from osteotwin.rounds.actions import ACTION_COUNT, all_controls, control_vector
from osteotwin.rounds.policy import greedy_safe_action
from osteotwin.rounds.reward import STRAIN_THRESHOLD
from osteotwin.rounds.safety import safe_action_mask
from osteotwin.theatre.ledger import save_checkpoint
from osteotwin.theatre.planner_fit import fit_planner
from osteotwin.theatre.surrogate_fit import fit_surrogate
from osteotwin.theatre.twin_fit import fit_twin

LOGGER = logging.getLogger("osteotwin")
COMMANDS = ("fit-surrogate", "fit-twin", "fit-planner", "evaluate", "simulate", "export")


def _extract_config(arguments: list[str]) -> tuple[str | None, list[str]]:
    if "--config" in arguments:
        position = arguments.index("--config")
        return arguments[position + 1], arguments[:position] + arguments[position + 2 :]
    return None, arguments


def _checkpoint_dir(config: ExperimentConfig) -> Path:
    directory = Path(config.output_dir) / config.name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _surrogate_quality(config: ExperimentConfig, model: torch.nn.Module) -> float:
    mesh, reference = synthesize_mesh(
        config.data.seed + 9991,
        shape=config.mesh_shape(),
        spacing=config.data.spacing,
        heterogeneous=config.model.use_material_heterogeneity,
    )
    output = model(mesh)
    return float(r_squared(output.displacement.detach(), reference.displacement))


def _run_simulation(config: ExperimentConfig) -> tuple[float, int]:
    twin_result = fit_twin(config)
    planner_result = fit_planner(config)
    twin = twin_result.model
    critic = planner_result.model
    covariates = torch.tensor([0.5, 0.4, 0.0, 0.1])
    state = initial_state(config.data.callus_elements, covariates, config.data.seed)
    hidden = twin.initial_hidden(torch.device("cpu"))
    controls = all_controls()
    violations = 0
    for _ in range(config.train.horizon):
        with torch.no_grad():
            q_values = critic(flatten_state(state))
            mask = safe_action_mask(twin, state, controls, hidden)
            action = greedy_safe_action(q_values, mask)
            state, hidden = twin.step(state, control_vector(action), hidden)
        if float(state.strain.max()) >= STRAIN_THRESHOLD:
            violations += 1
    return float(state.fractions[:, BONE].mean()), violations


def _dispatch(command: str, config: ExperimentConfig) -> None:
    if command == "fit-surrogate":
        result = fit_surrogate(config)
        save_checkpoint(
            str(_checkpoint_dir(config) / "surrogate.pt"),
            result.model.state_dict(),
            config.data.seed,
        )
        LOGGER.info(
            "surrogate final_loss=%.6f r2=%.4f",
            result.final_loss,
            _surrogate_quality(config, result.model),
        )
    elif command == "fit-twin":
        result_twin = fit_twin(config)
        save_checkpoint(
            str(_checkpoint_dir(config) / "twin.pt"),
            result_twin.model.state_dict(),
            config.data.seed,
        )
        LOGGER.info("twin final_loss=%.6f", result_twin.final_loss)
    elif command == "fit-planner":
        result_planner = fit_planner(config)
        save_checkpoint(
            str(_checkpoint_dir(config) / "planner.pt"),
            result_planner.model.state_dict(),
            config.data.seed,
        )
        LOGGER.info("planner final_loss=%.6f", result_planner.final_loss)
    elif command == "evaluate":
        surrogate = fit_surrogate(config)
        twin = fit_twin(config)
        planner = fit_planner(config)
        clinicians = torch.zeros(ACTION_COUNT, dtype=torch.long)
        proposals = torch.zeros(ACTION_COUNT, dtype=torch.long)
        agreement = concordance(proposals, clinicians)
        LOGGER.info(
            "evaluate surrogate_r2=%.4f twin_loss=%.6f planner_loss=%.6f concordance=%.1f",
            _surrogate_quality(config, surrogate.model),
            twin.final_loss,
            planner.final_loss,
            float(agreement),
        )
    elif command == "simulate":
        bone, violations = _run_simulation(config)
        LOGGER.info("simulate end_bone_fraction=%.4f violations=%d", bone, violations)
    elif command == "export":
        surrogate = fit_surrogate(config)
        twin = fit_twin(config)
        planner = fit_planner(config)
        directory = _checkpoint_dir(config)
        save_checkpoint(
            str(directory / "surrogate.pt"), surrogate.model.state_dict(), config.data.seed
        )
        save_checkpoint(str(directory / "twin.pt"), twin.model.state_dict(), config.data.seed)
        save_checkpoint(str(directory / "planner.pt"), planner.model.state_dict(), config.data.seed)
        LOGGER.info("export wrote 3 checkpoints to %s", str(directory))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s %(message)s")
    raw = list(sys.argv[1:]) if argv is None else list(argv)
    if not raw or raw[0] not in COMMANDS:
        LOGGER.error(
            "usage: osteotwin {%s} [--config PATH] [--group.field VALUE]", "|".join(COMMANDS)
        )
        return 1
    command = raw[0]
    config_path, rest = _extract_config(raw[1:])
    config = simple_parsing.parse(ExperimentConfig, args=rest, config_path=config_path)
    _dispatch(command, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
