from __future__ import annotations

import torch

from osteotwin.admission.meshing import synthesize_mesh
from osteotwin.imaging import Surrogate, surrogate_loss


def test_surrogate_output_shapes() -> None:
    mesh, _ = synthesize_mesh(0, shape=(3, 3, 4))
    model = Surrogate(latent_dim=16, rounds=2)
    output = model(mesh)
    nodes = mesh.num_nodes
    assert output.displacement.shape == (nodes, 3)
    assert output.strain.shape == (nodes, 3, 3)
    assert output.stress.shape == (nodes, 3, 3)
    assert output.residual.shape == (nodes, 3)


def test_surrogate_every_parameter_receives_gradient() -> None:
    mesh, reference = synthesize_mesh(0, shape=(3, 3, 4))
    model = Surrogate(latent_dim=16, rounds=2)
    output = model(mesh)
    loss = surrogate_loss(output, mesh, reference).total
    loss.backward()
    grads = [parameter.grad for parameter in model.parameters()]
    assert all(grad is not None for grad in grads)
    assert any(float(grad.abs().sum()) > 0.0 for grad in grads if grad is not None)


def test_surrogate_overfits_single_mesh() -> None:
    torch.manual_seed(0)
    mesh, reference = synthesize_mesh(1, shape=(3, 3, 4))
    model = Surrogate(latent_dim=32, rounds=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    last = 0.0
    for step in range(80):
        output = model(mesh)
        terms = surrogate_loss(output, mesh, reference, use_pde_loss=False)
        optimizer.zero_grad()
        terms.total.backward()
        optimizer.step()
        if step == 0:
            first = float(terms.data.detach())
        last = float(terms.data.detach())
    assert first is not None
    assert last < 0.5 * first
