# Observability and Identifiability (`EN-ALG-25`..`EN-ALG-32`, `EN-ALG-73`)

Implemented in `enter_neuro.extended.observability` and `enter_neuro.extended.fibre_resolution`:

- **`EN-ALG-25` (`minimal_observable_supply`)**: Weighted minimum-cost hitting-set selection
  (exact branch-and-bound for $m \le 18$, greedy cost-effectiveness above) inspired by `Coeff-Supply-A`.
- **`EN-ALG-26` (`joint_nullspace_defect`)**: Exact SVD nullspace projection $\|B P_{\ker A}\|_2$
  and multimodal incremental defect diagnostics inspired by `Fibre-Res-A`.
- **`EN-ALG-27` (`conditional_fibre_refinement`)**: Cross-fitted out-of-fold risk reduction
  $\Delta R = R(Z) - R(Z, W)$ inspired by `Big-Obs-Fibre-A`.
- **`EN-ALG-28` (`hidden_rule_bayes_ceiling`)**: Discrete posterior Bayes accuracy ceiling $A^*(Z)$
  and irreducible risk $R^*(Z) = 1 - A^*(Z)$ inspired by `Psy03-D`.
- **`EN-ALG-29` (`observational_equivalence_partition`)**: Transitive quantization/hash equivalence
  classes $O(x_i) = O(x_j)$ with class target entropy and variance (`En03-A`).
- **`EN-ALG-30` (`hypercube_affinity_risk_audit`)**: Assouad hypercube neighboring total-variation
  affinities and Hamming lower bound (`Math02-C`).
- **`EN-ALG-31` (`observation_deadline_inversion`)**: Minimal duration $t_{\min}(\alpha)$ and
  lower-confidence duration $t_{\mathrm{cert}}(\alpha)$ returning `NOT_REACHED` without extrapolation (`I-D-Deadline-A`).
- **`EN-ALG-32` (`nonlinear_identifiability_gap`)**: Global $\varepsilon$-fibre diameter vs local
  Jacobian nullspace defect (`Em13-A` + `Fibre-Res-A`).
- **`EN-ALG-73` (`neural_fibre_resolution_engine`, NFRE)**: Budgeted weighted multi-coverage
  measurement selection supporting redundancy requirements $r_u \ge 1$.
