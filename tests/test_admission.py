from __future__ import annotations

import torch

from osteotwin.admission.densitometry import modulus_from_density
from osteotwin.admission.meshing import synthesize_mesh
from osteotwin.admission.registry import cohort_splits, synthesize_cohort
from osteotwin.rounds.actions import ACTION_COUNT


def test_mesh_generation_is_reproducible() -> None:
    first, _ = synthesize_mesh(7, shape=(3, 3, 4))
    second, _ = synthesize_mesh(7, shape=(3, 3, 4))
    assert torch.equal(first.density, second.density)
    assert torch.equal(first.nodes, second.nodes)


def test_modulus_monotonic_in_density() -> None:
    density = torch.tensor([0.2, 0.6, 1.2, 1.8])
    modulus = modulus_from_density(density)
    assert torch.all(modulus[1:] > modulus[:-1])


def test_homogeneous_modulus_is_constant() -> None:
    density = torch.tensor([0.2, 0.6, 1.2, 1.8])
    modulus = modulus_from_density(density, heterogeneous=False)
    assert torch.allclose(modulus, modulus[0].expand_as(modulus))


def test_cohort_split_sizes() -> None:
    cohort = synthesize_cohort(42, ACTION_COUNT, size=20)
    train, val, test = cohort_splits(cohort, (12, 4, 4))
    assert (len(train), len(val), len(test)) == (12, 4, 4)
