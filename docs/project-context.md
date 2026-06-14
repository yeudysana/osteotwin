# Project Context

    project_name       : osteotwin                                  [HIGH]
    domain             : orthopaedic trauma - patient-specific      [HIGH]
                         biomechanical digital twin + physics-
                         constrained RL treatment planning
    framework          : PyTorch 2.x, hand-written message passing  [HIGH]
                         (no torch_geometric dependency)
    venue              : IEEE Journal of Biomedical and Health       [HIGH]
                         Informatics (JBHI)
    primary_datasets   : 3 datasets (see below)                      [HIGH]
    compute_target     : 1x NVIDIA A100 80GB; ~34 A100-hours total  [HIGH]
    hparams_reference  : Methods F + Tables I/II                     [HIGH]
    supp_path          : none found (single-file manuscript)
    extra_signals      : Eq. 1-12; 8 ablation rows (Table II);
                         10-seed protocol; verbatim availability
                         statement recorded below (docs only)

    NEEDS_USER_DECISION: 0
    Status: resolved.

## Executive summary

The manuscript introduces DT-PIRL, a three-stage decision-support framework for
orthopaedic trauma that couples a physics-informed neural surrogate, a temporal
mechanobiological digital twin, and a physics-constrained offline reinforcement
learning planner. This release re-homes the model under the package name
`osteotwin` and is organised as a perioperative care-pathway: admission (data
intake), imaging (the surrogate), recovery (the temporal twin), rounds (the
planner), audit (evaluation), and theatre (training orchestration).

## 1. project_name

`osteotwin`. The manuscript model acronym DT-PIRL collides with an unrelated
sibling package, so the package is named from the two load-bearing content words
of the title (bone + digital twin). The import name, console entry, and logger
root all use `osteotwin`.

## 2. supp_path

No supplementary archive accompanies the manuscript; all equations, tables, and
hyperparameters are in the main text (Methods, Tables I-V). Derived value: none.

## 3. domain

Orthopaedic trauma management for long-bone fractures (tibial shaft, femoral
neck, distal radius, ankle). Three coupled sub-problems: real-time
patient-specific biomechanics from CT-derived meshes, temporal fracture-healing
simulation under mechanobiological rules, and safe sequential treatment planning
(weight-bearing, fixation adjustment, monitoring cadence). Source: Title;
Abstract; Section I; Fig. 1.

## 4. framework

PyTorch 2.x with `torch.nn`. The surrogate is a graph network whose
encode-process-decode message passing (Eq. 4) is implemented directly with
scatter-add over an explicit edge list; no `torch_geometric` is required. The
manuscript states PyTorch 2.1 and PyTorch Geometric 2.4 (Methods F); since the
message-passing operator in Eq. 4 is the generic permutation-invariant form, it
is implemented natively, which keeps the install self-contained and removes a
heavy optional dependency. The temporal twin uses `torch.nn.GRU`; the planner
uses dense `torch.nn` Q-networks. Source: Methods B (Eq. 4), Methods F.

## 5. venue

IEEE Journal of Biomedical and Health Informatics. Source: running page header on
every page ("IEEE JOURNAL OF BIOMEDICAL AND HEALTH INFORMATICS").

## 6. primary_datasets

1. Lower-extremity bone CT models (Fischer database of segmentations and surface
   models of lower-limb bones from cadaver CT, 20+ donors).
   - version: as published on Zenodo
   - license: CC-BY-NC-SA
   - access: https://doi.org/10.5281/zenodo.8270364
   - role: patient-specific tetrahedral meshes and FEM benchmark geometries
     (N=150 benchmark geometries). Source: Methods E-1, ref [50][51].
2. OrthoLoad in vivo joint loading.
   - version: public database snapshot
   - license: free for non-commercial research (registration via the OrthoLoad
     portal); confirm terms at source.
   - access: https://orthoload.com
   - role: in vivo force boundary conditions, 10 subjects x 9 activities of daily
     living; N=90 validation set. Source: Methods E-1, ref [52].
3. MIMIC-IV v3.1.
   - version: 3.1
   - license: PhysioNet credentialed access (restricted; not redistributable)
   - access: https://physionet.org/content/mimiciv/3.1/
   - role: retrospective trauma cohort, 518 cases (350 train / 60 val / 108 test)
     for planning concordance, violation, and WIS metrics. Source: Methods E-2,
     ref [53]. Marked RESTRICTED: cannot be shipped; this release ships a
     deterministic seeded synthetic cohort generator with the same schema.

## 7. compute_target

- Training hardware: 1x NVIDIA A100 80GB; Intel Xeon Platinum 8360Y 2.4 GHz, 512
  GB RAM; PyTorch 2.1 + PyTorch Geometric 2.4.
- FEM references: FEniCS on a 64-core Intel Xeon Gold 6338 2.0 GHz, 256 GB RAM.
- Wall-clock (Table IV / Methods F): PINS 18 h, ADT GRU 4 h, PCRL 12 h; total
  ~34 A100-hours.
- End-to-end patient-specific inference: 38.5 s vs 2.8 h FEM, a 262x speedup.
  Component inference: PINS 4.2 ms, ADT step 12.5 ms, ADT 84-step trajectory 1.05
  s, PCRL 45-action policy eval 81 ms. Source: Table IV, Methods F.

## 8. hparams_reference

Methods F and Tables I-II:
- PINS: latent dim d=128, L=6 message-passing rounds, ~8.4M parameters, 500
  epochs, Adam, initial lr 1e-3 with cosine annealing, loss weights
  lambda_PDE=1e-2, lambda_BC=1e-1.
- ADT: GRU with 2 layers x 256 hidden units; 84 daily timesteps (12 weeks).
- PCRL: CQL, discount gamma=0.99, conservatism alpha=5.0, lr 3e-4, 200,000
  gradient updates; 45 composite actions (5 weight-bearing x 3 fixation x 3
  monitoring); healing-strain threshold tau_IFS=0.10.
- Material moduli-density laws: cortical E = 2065 * rho^3.09 GPa, trabecular
  E = 1904 * rho^1.64 GPa.
- Protocol: 10 seeds {42, 123, 256, 389, 512, 678, 741, 853, 927, 1024}; 95% CI;
  paired bootstrap with 10,000 resamples; Holm-Bonferroni across 9 primary tests.

## 9. extra_signals

- Algorithm content: numbered equations Eq. 1-12 (governing PDE, Hooke, BCs,
  message passing, PINS loss, ADT state, Lacroix-Prendergast rules, temporal
  update, reward, safe-action mask, CQL objective, safe policy).
- Ablations (Table II): w/o physics loss, w/o ADT, w/o physics constraint, w/o
  CQL conservatism, w/o material heterogeneity, random input, mean predictor,
  equal budget.
- No released checkpoints; no proprietary tokenizer.
- Verbatim code-availability statement (kept here, deliberately not in README):
  "DT-PIRL (PINS, ADT, PCRL) will be released upon reasonable request to
  Editors/Reviewers; full open-source release with trained weights and
  reproduction scripts will follow publication."
- Citation target: IEEE JBHI manuscript (BibTeX kept in docs only).
