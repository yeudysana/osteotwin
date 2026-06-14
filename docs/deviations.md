# Deviations

Every entry records a place where this release departs from a literal reading of
the manuscript, with the paper anchor and the reason.

1. Message passing without PyTorch Geometric.
   - Anchor: Methods B, Eq. 4; Methods F (states PyTorch Geometric 2.4).
   - Deviation: the encode-process-decode operator is implemented with a plain
     `torch` scatter-add (osteotwin/instruments.py, osteotwin/imaging/relay.py)
     instead of importing torch_geometric.
   - Reason: Eq. 4 is the generic permutation-invariant message-passing form, so
     it is expressed natively; this removes a heavy optional dependency and keeps
     the install self-contained. Numerics are unchanged.

2. Restricted datasets replaced by deterministic synthetic generators.
   - Anchor: Methods E-1, E-2 (cadaver CT, OrthoLoad, MIMIC-IV v3.1).
   - Deviation: osteotwin/admission/* generates seeded synthetic meshes, ADL
     force sets, and a MIMIC-shaped trauma cohort (350/60/108) with the same
     schema and stratification keys.
   - Reason: the CT cadaver set is CC-BY-NC-SA, OrthoLoad needs registration, and
     MIMIC-IV is credentialed and non-redistributable. The model code is faithful
     to the equations; only the data source is substituted. Real loaders can be
     dropped into the same module boundary.

3. Strain and PDE residual on the graph.
   - Anchor: Methods B, Eqs. 1-3, 5.
   - Deviation: strain and the Navier-Cauchy residual are obtained by autograd of
     the network output with respect to node coordinates
     (osteotwin/imaging/elasticity.py); because the surrogate aggregates over
     neighbours, the per-node gradient carries neighbour coupling rather than a
     pure pointwise derivative.
   - Reason: this is the standard collocation form of a graph PINN; the residual
     enters the loss as a soft penalty with weight lambda_PDE exactly as in Eq. 5.

4. Octahedral shear at element resolution.
   - Anchor: Methods C, Eq. 7.
   - Deviation: the adaptive twin tracks a scalar interfragmentary-strain field
     per callus element and treats it as the octahedral shear input to the
     Lacroix-Prendergast rules (osteotwin/recovery/mechanobiology.py).
   - Reason: the twin advances tissue fractions at element granularity rather than
     re-solving the full tensor field each day; the thresholds (0.0375, 0.10, and
     3 um/s) are applied verbatim.

5. Implant stress proxy in the safety mask.
   - Anchor: Methods D, Eqs. 9-10.
   - Deviation: peak implant stress is modelled as a linear function of the peak
     interfragmentary strain (osteotwin/rounds/safety.py) for the per-action
     pre-screen.
   - Reason: a full implant-interface stress solve per candidate action is out of
     scope for the offline planner pre-screen; the mask still enforces both the
     strain threshold and an implant-yield threshold as written in Eq. 10.

6. Two configuration scales.
   - Anchor: Methods F (training scale) and Section R3 of the build protocol.
   - Deviation: configs/experiment/_smoke.yaml runs a tiny model for unit tests
     only; configs/experiment/main.yaml carries the paper-scale hyperparameters.
   - Reason: the smoke config exists solely to keep the test suite fast and is
     never used for reporting.
