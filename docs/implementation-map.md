# Implementation map

Source code in this release carries no inline comments and no docstrings. This
table is the single place where every paper equation, table, ablation, and
metric is tied to the file that implements it.

## Equations

| Paper item | Where | Module | Notes |
|---|---|---|---|
| Eq. 1 Navier-Cauchy equilibrium | osteotwin/imaging/elasticity.py | `navier_cauchy_residual` | divergence of Cauchy stress + body force, via autograd |
| Eq. 2 Hooke / strain-displacement | osteotwin/imaging/elasticity.py | `small_strain`, `isotropic_stress` | symmetric gradient; lambda, mu from E, nu |
| Eq. 3 boundary conditions | osteotwin/imaging/elasticity.py, objective.py | `boundary_residual` | Dirichlet on fixed nodes, traction on loaded nodes |
| Eq. 4 message passing | osteotwin/imaging/relay.py | `MessageRound` | h_i^{l+1} = phi(h_i, sum_j psi(h_i,h_j,e_ij)), L=6 |
| Eq. 5 PINS loss | osteotwin/imaging/objective.py | `surrogate_loss` | L_data + lambda_PDE L_PDE + lambda_BC L_BC |
| moduli-density laws | osteotwin/admission/densitometry.py | `modulus_from_density` | cortical 2065 rho^3.09, trabecular 1904 rho^1.64 GPa |
| Eq. 6 ADT state | osteotwin/recovery/state.py | `CallusState`, `flatten_state` | [c_t, eps_IFS, g_t, v_t, p_t] |
| Eq. 7 Lacroix-Prendergast | osteotwin/recovery/mechanobiology.py | `tissue_fate`, `octahedral_shear` | thresholds gamma 0.0375/0.10, v 3 um/s |
| Eq. 8 temporal update | osteotwin/recovery/timeline.py | `AdaptiveTwin.step` | f_mech + f_GRU residual |
| Eq. 9 reward | osteotwin/rounds/reward.py | `healing_reward` | w1 dh + w2(1-c) - w3 strain - w4 implant |
| Eq. 10 safe-action mask | osteotwin/rounds/safety.py | `safe_action_mask` | eps_IFS < tau_IFS and sigma_impl < sigma_yield |
| Eq. 11 CQL objective | osteotwin/rounds/critic.py | `conservative_loss` | logsumexp term + behaviour term + Bellman term |
| Eq. 12 safe policy | osteotwin/rounds/policy.py | `greedy_safe_action` | argmax of Q over safe set |

## GNN surrogate detail (Methods B)

| Component | Module | Notes |
|---|---|---|
| node/edge features | osteotwin/imaging/features.py | position, E, nu, rho, fixed flag, traction; edge rel-pos + distance |
| encoder MLPs -> R^d | osteotwin/imaging/encoder.py | d=128 |
| processor (6 rounds) | osteotwin/imaging/relay.py | permutation-invariant sum aggregation |
| decoder MLP -> u_hat | osteotwin/imaging/readout.py | stress/strain from u via autograd |
| assembled surrogate | osteotwin/imaging/__init__.py | `Surrogate` ties encode-process-decode |

## ADT detail (Methods C)

| Component | Module | Notes |
|---|---|---|
| 5 tissue phenotypes | osteotwin/recovery/phenotype.py | hematoma, granulation, fibrous, cartilage, bone |
| mechanistic update f_mech | osteotwin/recovery/mechanobiology.py | tissue-fraction flow toward Eq. 7 fate |
| GRU residual f_GRU | osteotwin/recovery/residual.py | 2 layers x 256 hidden |
| 84-day rollout | osteotwin/recovery/timeline.py | daily resolution, 12 weeks |

## PCRL detail (Methods D)

| Component | Module | Notes |
|---|---|---|
| 45-action grid | osteotwin/rounds/actions.py | 5 weight-bearing x 3 fixation x 3 monitoring |
| reward Eq. 9 | osteotwin/rounds/reward.py | clinical + biomechanical penalties |
| safe mask Eq. 10 | osteotwin/rounds/safety.py | biophysical pre-screen of all 45 actions |
| CQL critic Eq. 11 | osteotwin/rounds/critic.py | alpha=5.0 conservatism |
| safe greedy policy Eq. 12 | osteotwin/rounds/policy.py | argmax over safe set |

## Datasets and synthetic stand-ins (Methods E)

| Dataset | Module | Notes |
|---|---|---|
| CT meshes + FEM reference | osteotwin/admission/meshing.py | deterministic seeded tetra-lattice + analytic reference field |
| OrthoLoad ADL forces | osteotwin/admission/loading.py | 9 ADLs x 10 subjects synthetic traction vectors |
| MIMIC-IV trauma cohort | osteotwin/admission/registry.py | 518-case schema (350/60/108) with AO/OTA + EHR covariates |

## Metrics and statistics (Methods E-3, E-4; Tables I, III, V)

| Metric | Module | Notes |
|---|---|---|
| R^2 | osteotwin/audit/metrics.py | `r_squared` |
| relative L2 (%) | osteotwin/audit/metrics.py | `relative_l2` |
| nodes < 1 mm (%) | osteotwin/audit/metrics.py | `within_tolerance` |
| concordance (%) | osteotwin/audit/metrics.py | `concordance` |
| violation rate (%) | osteotwin/audit/metrics.py | `violation_rate` |
| WIS (pp) | osteotwin/audit/metrics.py | `weighted_importance_sampling` |
| Cohen's kappa | osteotwin/audit/metrics.py | `cohen_kappa` |
| paired bootstrap (10k) | osteotwin/audit/statistics.py | `paired_bootstrap` |
| Holm-Bonferroni | osteotwin/audit/statistics.py | `holm_bonferroni` |
| pairwise super-additivity SI | osteotwin/audit/statistics.py | `superadditivity_index` |

## Reported tables

| Table | Covered by |
|---|---|
| Table I (16 baselines x 3 datasets) | configs/experiment/main.yaml + audit metrics |
| Table II (8 ablations) | configs/experiment/ablation_*.yaml + rounds/critic flags |
| Table III (AO/OTA + site strata) | audit/metrics.concordance with stratification keys in registry |
| Table IV (timing) | docs/repo-plan.md timing notes; theatre/* loops |
| Table V (retrospective kappa) | audit/metrics.cohen_kappa over registry cohort tiers |

## Ablation switches (Table II)

All ablations are config-selected through the dataclasses in osteotwin/config.py:
`use_pde_loss`, `use_twin`, `use_safety`, `use_cql_conservatism`,
`use_material_heterogeneity`, plus the `random_input` and `equal_budget`
diagnostic variants. Each maps to one Table II row; see configs/experiment/.
