# osteotwin — case record

A physics-informed surrogate, a mechanobiological digital twin, and a
physics-constrained reinforcement-learning planner for patient-specific
orthopaedic-trauma decision support, written up here as a clinical chart.

| Chart field | Entry |
|---|---|
| Service | orthopaedic trauma, lower-limb long-bone fractures |
| Package | `osteotwin` |
| Framework | PyTorch 2.x, hand-written graph message passing |
| Components | surrogate (PINS) · twin (ADT) · planner (PCRL) |
| Status | research code; synthetic stand-ins for restricted data |

## Presenting problem

Clinical scoring of fractures reads static radiographs and cannot price the
biomechanics of an individual injury, while patient-specific finite-element
analysis takes hours per case. We turn the finite-element solve into a
millisecond graph surrogate, evolve the fracture site day by day under
mechanobiological rules, and choose weight-bearing, fixation, and monitoring
actions that stay inside biomechanical safety limits.

## History of the present illness

Three care stages run end to end:

- `admission` reads CT-derived tetrahedral meshes, maps Hounsfield density to
  cortical and trabecular moduli, attaches OrthoLoad activity forces, and builds
  the trauma cohort.
- `imaging` is the surrogate: an encode-process-decode graph network whose
  displacement output yields stress and strain by autograd, trained with a data
  term, a Navier-Cauchy residual term, and a boundary term.
- `recovery` is the twin: Lacroix-Prendergast tissue rules plus a learned GRU
  residual advance callus tissue fractions over an 84-day horizon.
- `rounds` is the planner: a constrained Markov decision process over 45
  composite actions, solved with conservative Q-learning behind a safe-action
  mask.
- `audit` and `theatre` hold the metrics and the training orchestration.

## Workup and admission orders

Install with pip:

```bash
python -m pip install -e ".[dev]"
```

Install with conda:

```bash
conda env create -f environment.yml
conda activate osteotwin
python -m pip install -e .
```

Run in a container:

```bash
docker build -t osteotwin .
docker run --rm osteotwin evaluate --config configs/experiment/_smoke.yaml
```

Configuration is dataclass-based (`osteotwin/config.py`); pass a YAML file with
`--config` and override any field by its flat name, for example
`--epochs 2`, `--use_twin false`, `--planner_updates 1000`.

## Materials

| Dataset | Use | Access | License |
|---|---|---|---|
| Lower-limb CT bone models | meshes, FEM benchmark | https://doi.org/10.5281/zenodo.8270364 | CC-BY-NC-SA |
| OrthoLoad in vivo forces | loading boundary conditions | https://orthoload.com | non-commercial research |
| MIMIC-IV v3.1 | trauma planning cohort | https://physionet.org/content/mimiciv/3.1/ | PhysioNet credentialed |

The CT set is non-commercial, OrthoLoad needs registration, and MIMIC-IV is
credentialed and cannot be redistributed. `osteotwin/admission` ships
deterministic seeded synthetic stand-ins with the same schema so the pipeline
runs out of the box; `scripts/prepare_data.sh` points to the real sources.

## Operative procedure

```bash
osteotwin fit-surrogate --config configs/experiment/main.yaml
osteotwin fit-twin      --config configs/experiment/main.yaml
osteotwin fit-planner   --config configs/experiment/main.yaml
```

or the full course in one script:

```bash
bash scripts/launch_train.sh configs/experiment/main.yaml
```

Each of the eight Table II ablations has its own file, e.g.
`configs/experiment/ablation_no_physics_loss.yaml`.

## Post-operative orders and expected response

The table below maps each reported endpoint to the command that exercises it and
the value reported in the manuscript. Numeric reproduction needs the real
credentialed data; the synthetic path validates the end-to-end pipeline rather
than the published numbers.

| Endpoint | Command | Reported value |
|---|---|---|
| Surrogate accuracy (FEM benchmark) | `osteotwin evaluate --config configs/experiment/main.yaml` | R^2 0.938 +/- 0.011 |
| Surrogate relative L2 | same | 2.18% +/- 0.19 |
| Nodes within 1 mm | same | 97.7% +/- 0.6 |
| OrthoLoad in vivo validation | `osteotwin evaluate --config configs/experiment/supplementary_orthoload_validation.yaml` | R^2 0.929 +/- 0.013 |
| Planning concordance (MIMIC-IV) | `osteotwin evaluate --config configs/experiment/main.yaml` | 76.7% +/- 2.1 |
| Biomechanical violation rate | `osteotwin simulate --config configs/experiment/main.yaml` | 3.5% +/- 0.8 |
| Weighted importance sampling | same | +6.2 +/- 1.4 pp |
| Retrospective agreement | same | Cohen kappa 0.59 |

## Observations chart (compute budget)

| Item | Value |
|---|---|
| Training GPU | 1x NVIDIA A100 80GB |
| Training time | PINS 18 h + ADT 4 h + PCRL 12 h (~34 A100-hours) |
| End-to-end inference | 38.5 s per patient (262x over 2.8 h FEM) |
| Component latency | PINS 4.2 ms · ADT step 12.5 ms · 84-step 1.05 s · 45-action 81 ms |
| FEM reference | FEniCS on a 64-core Xeon node |

## Differential and limitations

The linear-elastic surrogate is appropriate for AO/OTA Type A and B fractures
(over 70% of managed cases); comminuted Type C cases dominated by
interfragmentary strain are flagged as exploratory and need a contact-aware
nonlinear constitutive extension. The retrospective cohort skews toward
higher-acuity ICU presentations, and agreement was assessed at a single centre.
See `docs/deviations.md` for the modelling choices made in this release.

## Discharge instructions

- Tests span shape, physics-invariant, threshold-boundary, overfit, gradient,
  metric, safety, determinism, and end-to-end checks: `make test`.
- Lint and types: `make lint && make type`.
- The safe-action mask is a hard gate: the planner never returns an action whose
  predicted interfragmentary strain or implant stress exceeds the limits in the
  constrained MDP.
- Treat the synthetic generators as scaffolding; wire the real sources into
  `osteotwin/admission` to reproduce the reported numbers.
