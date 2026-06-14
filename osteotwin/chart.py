from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class MeshBundle:
    nodes: torch.Tensor
    edges: torch.Tensor
    density: torch.Tensor
    youngs: torch.Tensor
    poisson: torch.Tensor
    fixed_mask: torch.Tensor
    traction: torch.Tensor
    body_force: torch.Tensor

    @property
    def num_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edges.shape[1])

    def to(self, device: torch.device) -> MeshBundle:
        return MeshBundle(
            nodes=self.nodes.to(device),
            edges=self.edges.to(device),
            density=self.density.to(device),
            youngs=self.youngs.to(device),
            poisson=self.poisson.to(device),
            fixed_mask=self.fixed_mask.to(device),
            traction=self.traction.to(device),
            body_force=self.body_force.to(device),
        )


@dataclass
class FieldReference:
    displacement: torch.Tensor
    stress: torch.Tensor
    strain: torch.Tensor


@dataclass
class CallusState:
    fractions: torch.Tensor
    strain: torch.Tensor
    geometry: torch.Tensor
    vascularity: torch.Tensor
    covariates: torch.Tensor

    @property
    def num_elements(self) -> int:
        return int(self.fractions.shape[0])


@dataclass
class TraumaCase:
    covariates: torch.Tensor
    ao_type: int
    site: int
    clinician_action: int
    behaviour_actions: torch.Tensor
    behaviour_rewards: torch.Tensor
    outcome: float
    tier: int
