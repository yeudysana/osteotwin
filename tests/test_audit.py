from __future__ import annotations

import pytest
import torch

from osteotwin.audit.metrics import cohen_kappa, concordance, r_squared, relative_l2
from osteotwin.audit.statistics import holm_bonferroni, paired_bootstrap, superadditivity_index


def test_r_squared_perfect_prediction() -> None:
    values = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert float(r_squared(values, values)) == pytest.approx(1.0)


def test_relative_l2_zero_for_match() -> None:
    values = torch.randn(10)
    assert float(relative_l2(values, values)) == pytest.approx(0.0, abs=1e-5)


def test_cohen_kappa_perfect_agreement() -> None:
    labels = torch.tensor([0, 1, 2, 1, 0, 2])
    assert float(cohen_kappa(labels, labels, 3)) == pytest.approx(1.0, abs=1e-5)


def test_concordance_counts_matches() -> None:
    model = torch.tensor([0, 1, 2, 3])
    clinician = torch.tensor([0, 1, 0, 0])
    assert float(concordance(model, clinician)) == pytest.approx(50.0)


def test_paired_bootstrap_detects_shift() -> None:
    first = torch.ones(50)
    second = torch.zeros(50)
    interval = paired_bootstrap(first, second, resamples=200, seed=0)
    assert interval.estimate == pytest.approx(1.0)
    assert interval.lower > 0.0


def test_holm_bonferroni_orders_rejection() -> None:
    decisions = holm_bonferroni([0.001, 0.04, 0.5])
    assert decisions[0] is True
    assert decisions[2] is False


def test_superadditivity_index_ratio() -> None:
    assert superadditivity_index(10.0, [5.0, 4.0]) == pytest.approx(10.0 / 9.0)
