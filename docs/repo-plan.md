# Repository plan

## Layout

A perioperative care-pathway, flat package (no `src/`). Each subpackage is a
phase of the clinical pathway; file names use clinical-engineering vocabulary.

```
osteotwin/
  __init__.py            version, public re-exports
  chart.py               typed records: MeshBundle, FieldReference, CallusState, TraumaCase
  instruments.py         shared neural primitives: stacked_mlp, segment_sum
  config.py              simple-parsing frozen dataclasses (model/data/train/experiment groups)
  console.py             CLI: fit-surrogate / fit-twin / fit-planner / evaluate / simulate / export
  admission/
    meshing.py           synthetic tetra-lattice meshes + analytic FEM reference field
    densitometry.py      Hounsfield-density -> modulus laws (Eq. material)
    loading.py           OrthoLoad ADL traction boundary conditions
    registry.py          MIMIC-style trauma cohort generator + AO/OTA + EHR covariates
  imaging/
    features.py          node/edge feature assembly
    encoder.py           encoder MLPs -> latent R^128
    relay.py             message-passing rounds (Eq. 4)
    readout.py           decoder MLP -> displacement
    elasticity.py        Hooke, small strain, Navier-Cauchy residual (Eq. 1-3)
    objective.py         PINS composite loss (Eq. 5)
    __init__.py          Surrogate assembly
  recovery/
    phenotype.py         tissue phenotype constants
    mechanobiology.py    Lacroix-Prendergast tissue fate (Eq. 7)
    residual.py          GRU residual dynamics f_GRU
    state.py             ADT state pack/unpack (Eq. 6)
    timeline.py          temporal update + 84-day rollout (Eq. 8)
    __init__.py          AdaptiveTwin assembly
  rounds/
    actions.py           45-action composite grid
    reward.py            reward (Eq. 9)
    safety.py            safe-action mask (Eq. 10)
    critic.py            CQL Q-network + conservative loss (Eq. 11)
    policy.py            safe greedy policy (Eq. 12)
    __init__.py          Planner assembly
  audit/
    metrics.py           R^2, L2, <1mm, concordance, violation, WIS, kappa
    statistics.py        paired bootstrap, Holm-Bonferroni, super-additivity index
  theatre/
    seeding.py           set_seed
    ledger.py            atomic checkpoint write/read (tmp + os.replace), seed stored
    schedule.py          cosine-annealed learning rate
    surrogate_fit.py     PINS training loop
    twin_fit.py          ADT training loop
    planner_fit.py       PCRL training loop
configs/ experiment/{main, ablation_*, supplementary_*, _smoke}.yaml + model/ data/ train/
tests/ varied kinds (see below)
docs/ project-context.md, implementation-map.md, deviations.md
scripts/ launch_train.sh, launch_eval.sh, prepare_data.sh
```

## Module responsibilities

- admission: turns a seed into a fully-specified `MeshBundle`, force set, and
  `TraumaCase` cohort, so every downstream stage runs without external data.
- imaging: the physics-informed surrogate; converts a mesh into displacement,
  stress, and strain fields with a Navier-Cauchy residual penalty.
- recovery: advances callus tissue fractions over 84 daily steps under
  Lacroix-Prendergast rules plus a learned GRU residual.
- rounds: the constrained MDP; selects weight-bearing, fixation, and monitoring
  actions that respect biomechanical safety masks.
- audit: pure-function metrics and resampling statistics, no model imports.
- theatre: orchestration only; seeding, checkpoints, schedules, training loops.

## Dependencies (pinned)

- python >= 3.10, < 3.14
- torch >= 2.1
- numpy >= 1.26
- pyyaml >= 6.0
- simple-parsing >= 0.1.5
- dev: pytest, ruff, black, isort, mypy

## Timing notes (Table IV)

Reported component inference on A100 80GB: PINS 4.2 ms, ADT step 12.5 ms, ADT
84-step 1.05 s, PCRL 45-action eval 81 ms, end-to-end 38.5 s (262x over 2.8 h
FEM). Training totals: PINS 18 h, ADT 4 h, PCRL 12 h.

## Test coverage (varied, not smoke-only)

- shape tests for surrogate, twin, planner forward passes
- physics invariants: rigid-body translation gives zero strain; PDE residual
  decreases under a single overfit step
- Lacroix-Prendergast threshold-boundary classification (Eq. 7)
- overfit-single-batch: surrogate fits one mesh to near-zero data loss
- gradient-flow: every trainable parameter receives a gradient
- metric correctness against closed-form references (R^2, kappa)
- safety invariant: selected action is always inside the safe set
- reward monotonicity in healing progress
- determinism: fixed seed reproduces fields bit-for-bit
- CQL conservative-loss sign behaviour
- end-to-end training smoke on configs/experiment/_smoke.yaml (2 steps)
