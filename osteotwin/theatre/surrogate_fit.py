from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.optim import Adam

from osteotwin.admission.meshing import patient_cohort
from osteotwin.chart import FieldReference
from osteotwin.config import ExperimentConfig
from osteotwin.imaging import Surrogate, surrogate_loss
from osteotwin.theatre.schedule import cosine_scheduler
from osteotwin.theatre.seeding import set_seed


@dataclass
class SurrogateResult:
    model: Surrogate
    history: list[float]
    final_loss: float


def _maybe_shuffle(reference: FieldReference, seed: int, enabled: bool) -> FieldReference:
    if not enabled:
        return reference
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(reference.displacement.shape[0], generator=generator)
    return FieldReference(
        displacement=reference.displacement[order],
        stress=reference.stress,
        strain=reference.strain,
    )


def fit_surrogate(config: ExperimentConfig) -> SurrogateResult:
    set_seed(config.data.seed)
    cohort = patient_cohort(
        config.data.seed,
        config.data.num_meshes,
        shape=config.mesh_shape(),
        spacing=config.data.spacing,
        heterogeneous=config.model.use_material_heterogeneity,
    )
    model = Surrogate(config.model.latent_dim, config.model.rounds)
    optimizer = Adam(model.parameters(), lr=config.train.lr)
    scheduler = cosine_scheduler(optimizer, config.train.epochs)

    history: list[float] = []
    for _ in range(config.train.epochs):
        epoch_loss = 0.0
        for index, (mesh, reference) in enumerate(cohort):
            target = _maybe_shuffle(reference, config.data.seed + index, config.data.random_input)
            output = model(mesh)
            terms = surrogate_loss(
                output,
                mesh,
                target,
                lambda_pde=config.train.lambda_pde,
                lambda_bc=config.train.lambda_bc,
                use_pde_loss=config.model.use_pde_loss,
            )
            optimizer.zero_grad()
            terms.total.backward()
            if config.train.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            optimizer.step()
            epoch_loss += float(terms.total.detach())
        scheduler.step()
        history.append(epoch_loss / max(len(cohort), 1))

    return SurrogateResult(model=model, history=history, final_loss=history[-1] if history else 0.0)
