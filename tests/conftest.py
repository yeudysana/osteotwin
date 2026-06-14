from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from osteotwin.config import ExperimentConfig, load_experiment


@pytest.fixture()
def repo_root() -> pathlib.Path:
    return ROOT


@pytest.fixture()
def smoke_path() -> str:
    return str(ROOT / "configs" / "experiment" / "_smoke.yaml")


@pytest.fixture()
def smoke_config(smoke_path: str) -> ExperimentConfig:
    return load_experiment(smoke_path)
