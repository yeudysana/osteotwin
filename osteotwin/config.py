from __future__ import annotations

from dataclasses import dataclass, field

import simple_parsing


@dataclass
class ModelConfig:
    latent_dim: int = 128
    rounds: int = 6
    gru_hidden: int = 256
    gru_layers: int = 2
    use_pde_loss: bool = True
    use_twin: bool = True
    use_safety: bool = True
    use_cql_conservatism: bool = True
    use_material_heterogeneity: bool = True


@dataclass
class DataConfig:
    seed: int = 42
    mesh_shape: list[int] = field(default_factory=lambda: [4, 4, 6])
    spacing: float = 4.0
    cohort_size: int = 518
    train_split: int = 350
    val_split: int = 60
    test_split: int = 108
    num_meshes: int = 8
    callus_elements: int = 16
    random_input: bool = False


@dataclass
class TrainConfig:
    lr: float = 1e-3
    planner_lr: float = 3e-4
    lambda_pde: float = 1e-2
    lambda_bc: float = 1e-1
    epochs: int = 500
    horizon: int = 84
    planner_updates: int = 200000
    cql_alpha: float = 5.0
    gamma: float = 0.99
    mech_rate: float = 0.12
    equal_budget: bool = False
    grad_clip: float = 0.0


@dataclass
class ExperimentConfig:
    name: str = "main"
    output_dir: str = "runs"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def mesh_shape(self) -> tuple[int, int, int]:
        values = self.data.mesh_shape
        return int(values[0]), int(values[1]), int(values[2])


def load_experiment(path: str) -> ExperimentConfig:
    parsed = simple_parsing.parse(ExperimentConfig, args=[], config_path=path)
    return parsed
