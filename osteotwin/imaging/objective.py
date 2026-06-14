from __future__ import annotations

from dataclasses import dataclass

import torch

from osteotwin.chart import FieldReference, MeshBundle
from osteotwin.imaging.readout import SurrogateOutput

DEFAULT_LAMBDA_PDE = 1e-2
DEFAULT_LAMBDA_BC = 1e-1


@dataclass
class LossTerms:
    data: torch.Tensor
    pde: torch.Tensor
    boundary: torch.Tensor
    total: torch.Tensor


def surrogate_loss(
    output: SurrogateOutput,
    mesh: MeshBundle,
    reference: FieldReference,
    lambda_pde: float = DEFAULT_LAMBDA_PDE,
    lambda_bc: float = DEFAULT_LAMBDA_BC,
    use_pde_loss: bool = True,
) -> LossTerms:
    data = torch.mean((output.displacement - reference.displacement) ** 2)
    pde = torch.mean(output.residual**2) if use_pde_loss else output.residual.new_zeros(())
    fixed = mesh.fixed_mask
    boundary = (
        torch.mean((output.displacement[fixed] - reference.displacement[fixed]) ** 2)
        if bool(fixed.any())
        else output.displacement.new_zeros(())
    )
    total = data + lambda_pde * pde + lambda_bc * boundary
    return LossTerms(data=data, pde=pde, boundary=boundary, total=total)
