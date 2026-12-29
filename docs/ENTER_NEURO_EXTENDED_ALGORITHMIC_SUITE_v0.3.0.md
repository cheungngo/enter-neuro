# ENTER-NEURO — Extended Algorithmic Research & Development Specification

**Suggested filename:** `ENTER_NEURO_EXTENDED_ALGORITHMIC_SUITE_v0.3.0.md`

**Target repository:** `cheungngo/enter-neuro`  
**Baseline:** `v0.2.0`  
**Proposed release:** `v0.3.0`  
**Research date:** December 29, 2026  
**Document status:** Research specification / proposed implementation  
**Primary mathematical source:** Enter Calculus Companion — Ngo Cheung  
**Compatibility target:** ENTER-SIS 4.4 + ENTER-KIS 2.0  
**Proposed algorithm range:** `EN-ALG-25` through `EN-ALG-80`

---

> **Research scope:** I searched the live Enter Calculus Companion manuscript registry, examined relevant mathematical and neural-network manuscript records, and cross-referenced them with the current GitHub README.
>
> The repository documents 24 existing algorithms, four BrainToken checkpoints, 16 modalities, and eight product-quantization codebooks containing 4,096 entries each. ([github.com](https://github.com/cheungngo/enter-neuro))
>
> The Companion contains substantially more potentially transferable mathematical structures than those explicitly represented in the existing algorithm table. Particularly promising sources include `Coeff-Supply-A`, `Math02-A/B/C`, `Psy03-C/D`, `Psy04-A/B`, `En03-A`, and `Fibre-Res-A`. ([enter.grok.me](https://enter.grok.me/browse))
>
> **Verification limitation:** This is a broad, targeted research survey, not a certification that every registered manuscript or every repository source file has been inspected. Direct retrieval of the repository's Python source was unavailable. The proposed algorithms below are designs, not claims of implemented, executed, experimentally validated, or publication-priority results.

---

# Table of contents

1. [Executive summary](#1-executive-summary)
2. [Research methodology](#2-research-methodology)
3. [Mathematical transfer policy](#3-mathematical-transfer-policy)
4. [Existing algorithm coverage](#4-existing-algorithm-coverage)
5. [Additional manuscript opportunities](#5-additional-manuscript-opportunities)
6. [Extended algorithm registry](#6-extended-algorithm-registry)
7. [Observability and identifiability](#7-observability-and-identifiability)
8. [Temporal memory and information recovery](#8-temporal-memory-and-information-recovery)
9. [Neural network resilience and structural repair](#9-neural-network-resilience-and-structural-repair)
10. [Representation geometry and multiscale analysis](#10-representation-geometry-and-multiscale-analysis)
11. [Causal structure and multimodal inference](#11-causal-structure-and-multimodal-inference)
12. [Statistical reliability and uncertainty](#12-statistical-reliability-and-uncertainty)
13. [Original algorithm proposals](#13-original-algorithm-proposals)
14. [Flagship integrated algorithm](#14-flagship-integrated-algorithm)
15. [Reference Python implementation](#15-reference-python-implementation)
16. [Repository architecture](#16-repository-architecture)
17. [Machine-readable registry](#17-machine-readable-registry)
18. [Experimental validation](#18-experimental-validation)
19. [Testing requirements](#19-testing-requirements)
20. [Integration with ENTER ecosystem](#20-integration-with-enter-ecosystem)
21. [Development roadmap](#21-development-roadmap)
22. [Research conclusions](#22-research-conclusions)
23. [Source register](#23-source-register)

---

# 1. Executive summary

## 1.1 Objective

Extend `enter-neuro` from a collection of mathematical neural-data audits into a framework capable of answering five fundamental questions:

1. **What information survives neural tokenization?**
2. **What information cannot be recovered from the available observations?**
3. **Which additional measurements would resolve the ambiguity?**
4. **How stable are the recovered relationships under perturbation, missingness, and distribution shift?**
5. **Which conclusions are reproducible, identifiable, or still unresolved?**

The proposed extension introduces **56 additional algorithm specifications**, bringing the combined registry to 80.

| Algorithm family | Existing | Proposed additions |
|---|---:|---:|
| Existing mathematical suite | 24 | — |
| Observability and identifiability | — | 8 |
| Temporal memory and information recovery | — | 8 |
| Neural resilience and structural repair | — | 8 |
| Representation geometry and multiscale analysis | — | 8 |
| Causal structure and multimodal inference | — | 8 |
| Statistical reliability and uncertainty | — | 8 |
| Original integrated algorithms | — | 8 |
| **Total** | **24** | **56** |

## 1.2 Most promising additions

The following algorithms should receive implementation priority.

| Priority | ID | Algorithm | Principal benefit |
|---|---|---|---|
| P0 | EN-ALG-25 | Minimal Observable Supply | Determines which measurements resolve ambiguity |
| P0 | EN-ALG-26 | Joint Nullspace Defect | Finds target information invisible to measurements |
| P0 | EN-ALG-33 | Complete Accessible Memory Audit | Detects undeclared decoder information |
| P0 | EN-ALG-43 | Recurrent Perturbation Certificate | Quantifies temporal instability |
| P0 | EN-ALG-57 | Scheduled Ancestor Audit | Separates possible influence from observed association |
| P0 | EN-ALG-65 | Hierarchical Exchangeability Audit | Prevents subject/session pseudoreplication |
| P0 | EN-ALG-73 | Neural Fibre Resolution Engine | Connects ambiguity detection with measurement selection |
| P0 | EN-ALG-74 | Token Information Survival Atlas | Maps information retained across representations |
| P0 | EN-ALG-79 | Counterexample-Guided Neural Audit | Searches for failures of claimed invariances |
| P0 | EN-ALG-80 | ENTER Neural Evidence Compiler | Consolidates evidence without promoting unsupported conclusions |

## 1.3 Central research proposal

The most consequential extension is to move from:

```text
Observe neural signals
    → tokenize
    → predict
    → report accuracy
```

to:

```text
Observe neural signals
    → declare accessible information
    → tokenize
    → characterize information loss
    → identify unresolved observational fibres
    → calculate additional measurement requirements
    → evaluate predictive recovery
    → test robustness and transferability
    → quantify uncertainty
    → compile scoped evidence
```

This introduces a distinction between **successful prediction** and **demonstrated identifiability**.

A model can predict accurately without uniquely identifying the underlying mechanism. Conversely, a weak decoder does not establish that the information is absent from the representation.

---

# 2. Research methodology

## 2.1 Source classification

Every proposed algorithm is assigned one of four provenance classes.

| Class | Meaning |
|---|---|
| `DOCUMENTARY_TRANSFER` | Inspired directly by an identified manuscript structure |
| `COMPOSITE_TRANSFER` | Combines structures from multiple manuscript records |
| `STANDARD_EXTENSION` | Established mathematical or statistical method adapted to the repository |
| `ORIGINAL_PROPOSAL` | New repository-level algorithm design or synthesis proposed here |

`ORIGINAL_PROPOSAL` does not establish worldwide mathematical novelty. A separate literature and prior-art review would be necessary before making such a claim.

## 2.2 Research selection criteria

Candidate algorithms were selected according to:

- Relevance to BrainToken representations.
- Relevance to electrophysiological and behavioral data.
- Mathematical interpretability.
- Ability to generate falsifiable outputs.
- Compatibility with grouped and longitudinal observations.
- Ability to expose failure rather than merely improve performance.
- Computational feasibility.
- Compatibility with the existing ENTER evidence policy.
- Limited duplication of the 24 documented algorithms.
- Potential integration with `enter-genomics` and `enter-conjectures`.

## 2.3 Evidence hierarchy

```text
LEVEL 0 — Documentary analogy
LEVEL 1 — Mathematical specification
LEVEL 2 — Executable implementation
LEVEL 3 — Synthetic property verification
LEVEL 4 — Real-data evaluation
LEVEL 5 — Independent cohort replication
LEVEL 6 — Independently reproduced scientific result
```

The proposed algorithms in this document begin at Levels 0–1, with selected unexecuted reference code supplied for implementation.

---

# 3. Mathematical transfer policy

The repository's existing policy must remain intact. Its README explicitly separates documentary analogies from mathematical premises and prevents automatic advancement of its standing research claims. ([github.com](https://github.com/cheungngo/enter-neuro))

The Companion likewise distinguishes registered manuscript results from documentary comparisons and does not present itself as a proof checker. ([enter.grok.me](https://enter.grok.me/))

## 3.1 Mandatory metadata

```python
TRANSFER_POLICY = {
    "transfer_status": "ANALOGY_DECLARED",
    "is_premise": False,
    "BAR_INCREMENT": 0,
    "host_c_created": False,
    "cortical_register_bar": "0/3",
    "time_machine_bar": "0/3",
}
```

## 3.2 Additional proposed safeguards

```python
SCIENTIFIC_POLICY = {
    "biological_mechanism_identified": False,
    "causal_identification_established": False,
    "quantum_process_identified": False,
    "clinical_validity_established": False,
    "independent_replication": False,
    "mathematical_novelty_verified": False,
}
```

These fields may only change through a separate, documented evidence-review process.

## 3.3 Prohibited inference shortcuts

The algorithms must never automatically infer:

| Observation | Unsupported conclusion |
|---|---|
| High neural decoding accuracy | Complete neural mechanism identified |
| Low reconstruction error | All task-relevant information retained |
| Temporal dependence | Causal influence established |
| Similar representation geometry | Identical biological computation |
| Low-dimensional embedding | Intrinsic physical dimensionality established |
| Persistent information | Quantum memory identified |
| Pruning fragility | Biological disease mechanism identified |
| Cross-species similarity | Shared cognitive experience demonstrated |
| Reduced ambiguity | Unique mechanistic explanation established |
| Mathematical analogy | Physical realization established |

---

# 4. Existing algorithm coverage

The documented baseline contains the following capabilities. The descriptions below summarize the supplied repository material rather than independently certify implementation correctness. ([github.com](https://github.com/cheungngo/enter-neuro))

| Existing ID | Principal capability | Recommended extension |
|---|---|---|
| EN-ALG-01 | Record and decoder distinction | Complete access inventory |
| EN-ALG-02 | Observational ambiguity | Minimal measurement selection |
| EN-ALG-03 | Joint-distribution ambiguity | Coupling feasibility optimization |
| EN-ALG-04 | Orbit invariance | Counterexample-guided testing |
| EN-ALG-05 | Clock capacity | Irregular sampling uncertainty |
| EN-ALG-06 | Dual-rate reconstruction | Multirate observability |
| EN-ALG-07 | Winding ambiguity | Persistent cycle tracking |
| EN-ALG-08 | Holonomy diagnostics | Multiscale geometric stability |
| EN-ALG-09 | Codebook capacity | Effective codebook utilization |
| EN-ALG-10 | Epoch dropout | Structured missingness sensitivity |
| EN-ALG-11 | History capacity | Complete memory-state accounting |
| EN-ALG-12 | Recovery frontier | Empirical resource-performance frontier |
| EN-ALG-13 | Euclidean embeddability | Cross-checkpoint geometry alignment |
| EN-ALG-14 | Temporal mode recovery | Model-order stability |
| EN-ALG-15 | Fisher identifiability | Global and nonlinear ambiguity |
| EN-ALG-16 | Multiscale smoothing | Local-to-global consistency |
| EN-ALG-17 | Sequential evidence | Multiple-stream evidence control |
| EN-ALG-18 | Linear drift removal | Irregular-time polynomial drift |
| EN-ALG-19 | Entropy continuity | Empirical token information survival |
| EN-ALG-20 | Host transfer | Population-support diagnostics |
| EN-ALG-21 | Pruning fragility | Structural memory and repair |
| EN-ALG-22 | Evidence tier propagation | Dependency-aware evidence compiler |
| EN-ALG-23 | Aging model diagnostics | Competing-model and confounding analysis |
| EN-ALG-24 | Diagnostic synthesis | Uncertainty-aware evidence integration |

## 4.1 Identified architectural gaps

Based on the documented interface, the most important opportunities are:

- Active selection of information-bearing measurements.
- Separation of local and global identifiability.
- Explicit accounting for unobserved decoder inputs.
- Longitudinal and hierarchical dependence audits.
- Separation between clean performance and stress tolerance.
- Measurement-specific ambiguity certificates.
- Uncertainty propagation across the complete analysis pipeline.
- Formal handling of insufficient evidence.

These are opportunities for extension, not assertions that equivalent functionality is absent from inaccessible source files.

---

# 5. Additional manuscript opportunities

## 5.1 High-value documentary sources

| Manuscript | Relevant mathematical structure | Proposed application |
|---|---|---|
| `Math00-A` | Recovery conventions | Metric and optimization separation |
| `Math00-B` | Access contracts | Decoder input inventory |
| `Math01-A` | Spectral stability | Representation perturbation |
| `Math02-A` | Generating and inverse relationships | Retained-feature reconstruction |
| `Math02-B` | Population versus individual recovery | Distributed neural evidence |
| `Math02-C` | Statistical indistinguishability | Neural decoding limits |
| `Math03-C` | Truncation boundaries | Representation-tail diagnostics |
| `Math04-A` | Distinct notions of rank | Effective representation capacity |
| `Coeff-Supply-A` | Separation and minimal supply | Measurement selection |
| `Big-Obs-Fibre-A` | Conditional ambiguity | Multimodal identifiability |
| `Fibre-Res-A` | Joint null defects | Invisible target components |
| `I-D-Deadline-A` | Deadline inversion | Minimum observation duration |
| `Psy01-A` | Cue margins and pruning | Robustness certificates |
| `Psy03-B` | Damage and structural persistence | Structural-memory simulations |
| `Psy03-C` | Recurrent stability and probes | Dynamics robustness |
| `Psy03-D` | Hidden-rule observability | Task ambiguity |
| `Psy04-A` | Delayed information queries | Memory benchmarks |
| `Psy04-B` | Complete accessible storage | Decoder side-information audits |
| `En03-A` | Observation boundaries | Access and mechanism distinction |

These opportunities are supported by the Companion's mathematical, observational-fibre, computational-network, and delayed-access manuscript records. ([enter.grok.me](https://enter.grok.me/))

## 5.2 Particularly important discoveries

### 5.2.1 `Coeff-Supply-A`

This is arguably the most useful addition beyond the existing README algorithm table.

Its central transferable idea is that resolving uncertainty can be formulated as a **measurement separation problem**.

Instead of asking:

> Can a more powerful neural decoder improve prediction?

Ask:

> Which additional observable would distinguish the states that the existing representation cannot distinguish?

The manuscript registry specifically describes a hitting-set formulation for supplied measurement maps. ([enter.grok.me](https://enter.grok.me/browse))

This motivates `EN-ALG-25` and `EN-ALG-73`.

### 5.2.2 `Psy03-C`

This manuscript distinguishes repeated inputs, probe performance, representation changes, and attributable intervention effects.

It also describes temporal perturbation bounds for recurrent networks. ([enter.grok.me](https://enter.grok.me/browse))

This motivates:

- Repeated-stimulus independence audits.
- Temporal perturbation certificates.
- Probe attribution controls.
- Separation of model changes from measurement changes.

### 5.2.3 `Psy03-D`

The manuscript provides a concrete example in which hidden task rules impose a population performance ceiling despite the availability of observation history.

The important transferable principle is that a model may fail because the task is observationally underdetermined, rather than because the model is insufficiently expressive. ([enter.grok.me](https://enter.grok.me/browse))

This motivates `EN-ALG-28` and `EN-ALG-46`.

### 5.2.4 `Psy04-A/B`

These manuscripts emphasize delayed-query benchmarks and complete accounting of information accessible at decoding time.

A narrowly specified classical benchmark cannot be interpreted correctly when undeclared memory, metadata, or side channels are available. ([enter.grok.me](https://enter.grok.me/browse))

This motivates `EN-ALG-33` through `EN-ALG-36`.

### 5.2.5 `En03-A`

This manuscript distinguishes recording interfaces, residual information, observable outcomes, and underlying mechanisms.

The corresponding neural application is to test whether different internal models can generate indistinguishable observable records. ([enter.grok.me](https://enter.grok.me/browse))

This motivates `EN-ALG-29`, `EN-ALG-58`, and `EN-ALG-63`.

---

# 6. Extended algorithm registry

## 6.1 Complete proposed registry

### A. Observability and identifiability

| ID | Proposed Python function | Source |
|---|---|---|
| EN-ALG-25 | `minimal_observable_supply` | Coeff-Supply-A |
| EN-ALG-26 | `joint_nullspace_defect` | Fibre-Res-A |
| EN-ALG-27 | `conditional_fibre_refinement` | Big-Obs-Fibre-A |
| EN-ALG-28 | `hidden_rule_bayes_ceiling` | Psy03-D |
| EN-ALG-29 | `observational_equivalence_partition` | En03-A |
| EN-ALG-30 | `hypercube_affinity_risk_audit` | Math02-C |
| EN-ALG-31 | `observation_deadline_inversion` | I-D-Deadline-A |
| EN-ALG-32 | `nonlinear_identifiability_gap` | Em13-A + Fibre-Res-A |

### B. Temporal memory and information recovery

| ID | Proposed Python function | Source |
|---|---|---|
| EN-ALG-33 | `complete_accessible_memory_audit` | Psy04-B |
| EN-ALG-34 | `delayed_query_benchmark` | Psy04-A |
| EN-ALG-35 | `query_freshness_audit` | Psy04-B |
| EN-ALG-36 | `persistent_register_control` | Psy03-C + En03-A |
| EN-ALG-37 | `distributed_population_recovery` | Math02-B |
| EN-ALG-38 | `retained_weight_inversion` | Math02-A |
| EN-ALG-39 | `temporal_information_half_life` | Composite |
| EN-ALG-40 | `multirate_observability_gramian` | Em10-A + standard methods |

### C. Neural resilience and structural repair

| ID | Proposed Python function | Source |
|---|---|---|
| EN-ALG-41 | `cue_margin_certificate` | Psy01-A |
| EN-ALG-42 | `pruning_schedule_equivalence` | Psy01-A |
| EN-ALG-43 | `recurrent_perturbation_certificate` | Psy03-C |
| EN-ALG-44 | `structural_memory_index` | Psy03-B |
| EN-ALG-45 | `repair_budget_optimizer` | Psy03-A/B |
| EN-ALG-46 | `rule_switch_observability` | Psy03-D |
| EN-ALG-47 | `probe_attribution_decomposition` | Psy03-C |
| EN-ALG-48 | `equal_performance_stress_gap` | Psy01-A |

### D. Representation geometry and multiscale analysis

| ID | Proposed Python function | Source |
|---|---|---|
| EN-ALG-49 | `effective_rank_spectrum` | Math04-A |
| EN-ALG-50 | `spectral_subspace_stability` | Math01-A |
| EN-ALG-51 | `local_global_gluing_audit` | Em09-C + Fibre-Res-A |
| EN-ALG-52 | `persistent_cycle_stability` | Chrono-NoClock-A |
| EN-ALG-53 | `cross_checkpoint_geometry_transport` | Math06-B |
| EN-ALG-54 | `multiscale_geometry_commutator` | Dual-Ledger-Smoothing-Residue-A |
| EN-ALG-55 | `representation_tail_budget` | Math03-C |
| EN-ALG-56 | `codebook_effective_capacity` | Math01-A/B + Math04-A |

### E. Causal structure and multimodal inference

| ID | Proposed Python function | Source |
|---|---|---|
| EN-ALG-57 | `scheduled_ancestor_audit` | Psy04-B |
| EN-ALG-58 | `observation_boundary_audit` | En03-A |
| EN-ALG-59 | `multimodal_coupling_bounds` | Big-Obs-Fibre-A |
| EN-ALG-60 | `cross_modal_redundancy_synergy` | Composite |
| EN-ALG-61 | `temporal_directionality_controls` | Standard extension |
| EN-ALG-62 | `population_overlap_audit` | Host-Transfer-A analogy |
| EN-ALG-63 | `mechanism_nonuniqueness_audit` | En03-A |
| EN-ALG-64 | `matched_intervention_contrast` | Psy03-D |

### F. Statistical reliability and uncertainty

| ID | Proposed Python function | Source |
|---|---|---|
| EN-ALG-65 | `hierarchical_exchangeability_audit` | Psy03-C + standard methods |
| EN-ALG-66 | `cluster_effective_sample_size` | Standard extension |
| EN-ALG-67 | `missingness_sensitivity_envelope` | Composite |
| EN-ALG-68 | `groupwise_calibration_shift` | Standard extension |
| EN-ALG-69 | `polynomial_drift_annihilator` | Mind-Obs-A/B analogy |
| EN-ALG-70 | `sequential_evidence_portfolio` | Math07-A analogy |
| EN-ALG-71 | `nested_uncertainty_propagation` | Composite |
| EN-ALG-72 | `replication_consistency_audit` | Math08-A-v3 analogy |

### G. Original integrated designs

| ID | Proposed Python function | Design |
|---|---|---|
| EN-ALG-73 | `neural_fibre_resolution_engine` | NFRE |
| EN-ALG-74 | `token_information_survival_atlas` | TISA |
| EN-ALG-75 | `counterfactual_codebook_ablation` | CCA |
| EN-ALG-76 | `cross_scale_observability_frontier` | CSOF |
| EN-ALG-77 | `neural_evidence_transport_matrix` | NETM |
| EN-ALG-78 | `ambiguity_aware_selective_decoder` | AASD |
| EN-ALG-79 | `counterexample_guided_neural_audit` | CGNA |
| EN-ALG-80 | `enter_neural_evidence_compiler` | ENEC |

---

# 7. Observability and identifiability

## EN-ALG-25 — Minimal Observable Supply

**Priority:** P0  
**Provenance:** `DOCUMENTARY_TRANSFER`  
**Source:** `Coeff-Supply-A`

### Objective

Determine the least-cost additional set of observations needed to separate task-relevant states.

### Mathematical formulation

Let:

- \(X=\{x_1,\ldots,x_n\}\) be a finite collection of candidate states.
- \(O_0(x)\) be the existing observation.
- \(T(x)\) be the target quantity.
- \(O_j(x)\) be candidate additional observations.
- \(c_j>0\) be observation costs.

Define unresolved pairs:

\[
U=
\left\{
(i,k):
d_0(O_0(x_i),O_0(x_k))\leq\epsilon_0,
\quad
d_T(T(x_i),T(x_k))>\tau
\right\}.
\]

Each candidate measurement resolves:

\[
S_j=
\left\{
(i,k)\in U:
d_j(O_j(x_i),O_j(x_k))>\epsilon_j
\right\}.
\]

The minimum-cost selection problem is:

\[
\min_{z\in\{0,1\}^m}
\sum_{j=1}^{m}c_jz_j
\]

subject to:

\[
\sum_{j:(i,k)\in S_j}z_j\geq1,
\qquad
\forall(i,k)\in U.
\]

### Neural application

Potential candidate observables include:

- Additional EEG channels.
- Additional temporal windows.
- A higher-resolution representation.
- Another BrainToken codebook.
- A synchronized behavioral observation.
- A different feature family.
- A permitted acquisition modality.

### Outputs

```json
{
  "unresolved_pairs_before": 120,
  "selected_observables": ["channel_group_3", "window_7"],
  "unresolved_pairs_after": 8,
  "fully_resolved": false,
  "selection_method": "weighted_greedy",
  "optimality_certified": false
}
```

*Illustrative output only.*

### Important limitation

Separation on a finite development dataset is not a population identifiability theorem. Selected observations must be evaluated on independent groups.

---

## EN-ALG-26 — Joint Nullspace Defect

**Priority:** P0  
**Source:** `Fibre-Res-A`

### Objective

Quantify whether a desired target contains components invisible to the measurement system.

For a linear observation:

\[
y=Ax
\]

and target:

\[
t=Bx,
\]

the target is exactly recoverable from the observations for all \(x\) if and only if:

\[
\ker(A)\subseteq\ker(B).
\]

Let:

\[
P_{\ker A}=I-A^\dagger A.
\]

Define the defect:

\[
D_{\mathrm{null}}=\|BP_{\ker A}\|_2.
\]

A normalized version is:

\[
D_{\mathrm{relative}}
=
\frac{\|BP_{\ker A}\|_2}{\|B\|_2}.
\]

The zero-target case is handled separately.

### Interpretation

| Result | Meaning |
|---|---|
| Zero in exact arithmetic | Target factors through observations |
| Small positive defect | Approximately invisible target direction |
| Large defect | Significant unobserved target component |
| Numerically unstable rank | Identification status unresolved |

### Extension

For multiple modalities:

\[
A_{\mathrm{joint}}=
\begin{bmatrix}
A_{\mathrm{EEG}}\\
A_{\mathrm{fMRI}}\\
A_{\mathrm{behavior}}
\end{bmatrix}.
\]

Measure the incremental reduction in nullspace defect after adding modalities.

This is a direct way to distinguish redundant measurements from complementary measurements under a declared linear model.

---

## EN-ALG-27 — Conditional Fibre Refinement

**Priority:** P1

Given observation \(Z\), additional observation \(W\), and target \(Y\), define the optimal squared-error risk:

\[
R(Z)=
\mathbb E\left[
\|Y-\mathbb E[Y\mid Z]\|^2
\right].
\]

Then:

\[
\Delta R =
R(Z)-R(Z,W).
\]

For square-integrable targets:

\[
\Delta R
=
\mathbb E
\left[
\|\mathbb E[Y\mid Z,W]-\mathbb E[Y\mid Z]\|^2
\right].
\]

### Proposed outputs

- Baseline observational ambiguity.
- Refined ambiguity.
- Incremental predictive information.
- Confidence interval.
- Group-specific effect.
- Sensitivity to observation noise.

Use cross-fitting for empirical estimation; a finite fitted decoder can produce a negative estimated gain.

---

## EN-ALG-28 — Hidden-Rule Bayes Ceiling

**Priority:** P0  
**Source:** `Psy03-D`

For discrete targets:

\[
A^*(Z)
=
\mathbb E_Z
\left[
\max_y P(Y=y\mid Z)
\right].
\]

The irreducible classification error is:

\[
R^*(Z)=1-A^*(Z).
\]

### Purpose

Distinguish between:

- Model underfitting.
- Missing context.
- Ambiguous task instructions.
- Unobserved experimental rule changes.
- Labels dependent on inaccessible information.

The specific three-quarter benchmark in `Psy03-D` is task-dependent and must not be transferred as a universal neural limit. ([enter.grok.me](https://enter.grok.me/browse))

---

## EN-ALG-29 — Observational Equivalence Partition

Define:

\[
x_i\sim x_j
\iff
O(x_i)=O(x_j).
\]

Construct equivalence classes under the declared observation map.

For each class compute:

- Class cardinality.
- Target entropy.
- Target variance.
- Within-class disagreement.
- Additional observable requirements.

For approximate observations, use declared quantization or clustering rules rather than assuming pairwise distance thresholds define a transitive relation.

---

## EN-ALG-30 — Hypercube Affinity Risk Audit

**Source:** `Math02-C`

For neighboring synthetic conditions \(v\) and \(v^{(j)}\), calculate:

\[
\operatorname{Aff}(P_v,P_{v^{(j)}})
=
1-\operatorname{TV}(P_v,P_{v^{(j)}}).
\]

Under uniform binary-coordinate hypotheses and Hamming loss, a lower bound can be constructed from the average neighboring affinity:

\[
R_{\mathrm{Hamming}}
\geq
\frac12\sum_{j=1}^{d}
\overline{\operatorname{Aff}}_j.
\]

### Application

Construct synthetic neural tasks with independently controlled:

- Frequency components.
- Phase offsets.
- Missing channels.
- Noise levels.
- Behavioral contexts.

Estimate whether any decoder could reliably distinguish the constructed alternatives under the declared statistical model.

Estimated affinities require their own uncertainty treatment before being presented as certified bounds.

---

## EN-ALG-31 — Observation Deadline Inversion

Given a cumulative recovery criterion \(A(t)\), define:

\[
t_{\min}(\alpha)
=
\inf\{t:A(t)\geq\alpha\}.
\]

For a confidence-aware threshold:

\[
t_{\mathrm{cert}}(\alpha)
=
\inf\{t:L(t)\geq\alpha\},
\]

where \(L(t)\) is a simultaneous lower confidence band.

Applications:

- Minimum recording duration.
- Minimum temporal context.
- Minimum number of observed epochs.
- Early stopping for sufficient measurements.

If no measured time satisfies the threshold, return `NOT_REACHED`, not an extrapolated duration.

---

## EN-ALG-32 — Nonlinear Identifiability Gap

For nonlinear observation \(f(x)\) and target \(g(x)\), define:

\[
D_{\epsilon}
=
\sup_{\substack{x,x'\in\mathcal X\\
\|f(x)-f(x')\|\leq\epsilon}}
\|g(x)-g(x')\|.
\]

Compare this global ambiguity against local Jacobian information:

\[
D_{\mathrm{local}}(x)
=
\|J_g(x)P_{\ker J_f(x)}\|_2.
\]

A locally identifiable system can remain globally ambiguous.

Numerically discovered counterexamples provide lower bounds on \(D_\epsilon\); failure to find counterexamples does not certify uniqueness.

---

# 8. Temporal memory and information recovery

## EN-ALG-33 — Complete Accessible Memory Audit

**Priority:** P0  
**Source:** `Psy04-B`

A decoder may inadvertently access information beyond the representation under evaluation.

Define the actual accessible state:

\[
M_t=
(Z_t,H_t,C_t,S_t,A_t),
\]

where:

- \(Z_t\): current tokens.
- \(H_t\): hidden decoder state.
- \(C_t\): context buffer.
- \(S_t\): subject or session information.
- \(A_t\): auxiliary metadata.

### Audit procedure

1. Declare all permitted inputs.
2. Inventory all actual decoder inputs.
3. Reset hidden state between independent units.
4. Remove unauthorized future information.
5. Compare token-only and complete-state performance.
6. Evaluate metadata-only performance.
7. Report unexplained residual dependence.

### Critical distinction

A benchmark limiting memory to \(m\) states is invalid if the actual decoder also retains additional accessible state.

---

## EN-ALG-34 — Delayed Query Benchmark

**Source:** `Psy04-A`

Generate two independent uniform bits:

\[
X_1,X_2\sim\operatorname{Bernoulli}(1/2).
\]

Encode them before revealing an independent query:

\[
Q\sim\operatorname{Uniform}\{1,2\}.
\]

The decoder predicts:

\[
Y=X_Q.
\]

Under a complete classical memory restricted to two accessible states:

\[
P(\hat Y=Y)\leq\frac34.
\]

The benchmark is explicitly discussed in the registered delayed-access manuscripts. ([enter.grok.me](https://enter.grok.me/browse))

### Neural interpretation

Use this as a **synthetic software benchmark** for controlled bottleneck experiments.

It is not a universal ceiling for neural systems or BrainToken representations, which may have substantially larger accessible memory.

---

## EN-ALG-35 — Query Freshness Audit

Assess whether the delayed query is predictable from pre-query information.

Define:

\[
I(Q;Z_{\mathrm{pre}}).
\]

Operationally:

- Train a pre-query classifier.
- Use independent grouped evaluation.
- Test against randomized-query controls.
- Inspect experimental schedules.
- Detect accidental deterministic ordering.

A query that is statistically independent of the encoded stimulus may still be available through metadata or scheduling. Both conditions must be checked separately.

---

## EN-ALG-36 — Persistent Register Control

Compare:

1. A reset-state model.
2. A persistent-state model.
3. An explicitly declared classical memory model.
4. A shuffled-history control.

Define:

\[
G_{\mathrm{persist}}
=
A_{\mathrm{persistent}}
-
A_{\mathrm{reset}}.
\]

Positive persistence gain suggests that historical information is useful. It does not uniquely identify how that information is stored.

---

## EN-ALG-37 — Distributed Population Recovery

**Source:** `Math02-B`

Evaluate neural information at different population sizes.

For a subset \(S_k\) of \(k\) channels:

\[
A(k)=
\mathbb E_{S_k}
\left[
\operatorname{Score}(Y,\hat Y_{S_k})
\right].
\]

Compare:

- Individual-channel recovery.
- Random subsets.
- Spatially contiguous subsets.
- Diversity-selected subsets.
- Complete population recovery.

### Output

A population recovery curve with confidence intervals.

The aim is to identify distributed predictive structure that is weak at the single-channel level but stronger when aggregated.

---

## EN-ALG-38 — Retained Weight Inversion

**Source:** `Math02-A`

For a declared polynomial:

\[
G(z)=\sum_{k=0}^{d}a_kz^k,
\]

recover coefficients from evaluations or derivatives.

For example:

\[
a_k=\frac{G^{(k)}(0)}{k!}.
\]

### Neural application

Construct an explicitly defined feature-retention polynomial under randomized masking.

Estimate contributions associated with feature subsets or retained feature counts.

### Safeguard

Do not assume arbitrary neural performance curves have an exact polynomial decomposition unless the masking design mathematically establishes one.

---

## EN-ALG-39 — Temporal Information Half-Life

Define a predictive gain above baseline:

\[
G(t)=A(t)-A_{\mathrm{baseline}}.
\]

When \(G(0)>0\), define:

\[
t_{1/2}
=
\inf\left\{
t:G(t)\leq\frac12G(0)
\right\}.
\]

Report:

- First crossing.
- Sustained crossing.
- Confidence interval.
- Nonmonotonicity.
- Censoring status.

For oscillatory or nonmonotonic memory curves, avoid fitting a single exponential without checking model adequacy.

---

## EN-ALG-40 — Multirate Observability Gramian

For linear dynamics:

\[
x_{t+1}=Ax_t,
\]

with modality-specific measurements:

\[
y_{m,t}=C_mx_t+\epsilon_{m,t},
\]

construct:

\[
W_o=
\sum_m
\sum_{t\in\mathcal T_m}
(A^t)^\top
C_m^\top R_{m,t}^{-1}
C_mA^t.
\]

### Diagnostics

- Numerical rank.
- Smallest eigenvalue.
- Condition number.
- Modality-specific contribution.
- Observation schedule sensitivity.

The calculation is conditional on the fitted or supplied dynamics and noise assumptions.

---

# 9. Neural network resilience and structural repair

These algorithms concern computational models and representation stress testing, not clinical interventions.

## EN-ALG-41 — Cue Margin Certificate

For classifier logits \(f(x)\), define the correct-class margin:

\[
m(x)=f_y(x)-\max_{j\neq y}f_j(x).
\]

If each logit is \(L\)-Lipschitz:

\[
\|\delta\|<
\frac{m(x)}{2L}
\]

is sufficient to preserve the predicted class when \(m(x)>0\).

Report:

- Certified radius.
- Empirical stress radius.
- Margin distribution.
- Group-specific robustness.

---

## EN-ALG-42 — Pruning Schedule Equivalence

**Source:** `Psy01-A`

Compare:

\[
M_{\mathrm{phased}}
\quad\text{and}\quad
M_{\mathrm{oneshot}}.
\]

For fixed weights, deterministic tie-breaking, nested magnitude masks, and equivalent final integer retention counts, the two procedures should agree.

The Companion explicitly distinguishes this fixed-weight setting from cases involving learning or re-ranking. ([enter.grok.me](https://enter.grok.me/browse))

Any difference should trigger investigation of:

- Training between pruning steps.
- Mask reactivation.
- Ties.
- Layer-specific allocation.
- Changed ranking criteria.

---

## EN-ALG-43 — Recurrent Perturbation Certificate

**Priority:** P0  
**Source:** `Psy03-C`

Let:

\[
h_t=F(h_{t-1},x_t).
\]

Assume:

\[
\|F(h,x)-F(h',x')\|
\leq
L_h\|h-h'\|+L_x\|x-x'\|.
\]

Then:

\[
\|\Delta h_T\|
\leq
L_h^T\|\Delta h_0\|
+
L_x\sum_{t=1}^{T}
L_h^{T-t}\|\Delta x_t\|.
\]

For bounded input perturbation \(\|\Delta x_t\|\leq\epsilon\):

\[
\|\Delta h_T\|
\leq
L_h^T\|\Delta h_0\|
+
L_x\epsilon
\frac{1-L_h^T}{1-L_h},
\]

when \(L_h\neq1\).

When \(L_h=1\):

\[
\|\Delta h_T\|
\leq
\|\Delta h_0\|+TL_x\epsilon.
\]

### Applications

- Token corruption.
- Missing patches.
- Quantization instability.
- Noise accumulation.
- Recurrent decoder robustness.

---

## EN-ALG-44 — Structural Memory Index

For binary model masks \(M_t\), define cumulative structural removal:

\[
S_t=1-\frac{\|M_t\|_0}{\|M_0\|_0}.
\]

Define persistent removal:

\[
P_{a,b}
=
\frac{
|\{i:M_{0,i}=1,\ M_{t,i}=0\ \forall t\in[a,b]\}|
}{
\|M_0\|_0
}.
\]

Keep separate:

- Structural persistence.
- Accuracy deterioration.
- Stress sensitivity.
- Repairability.

Structural persistence alone does not establish progressive functional vulnerability.

---

## EN-ALG-45 — Repair Budget Optimizer

For a computational network mask \(M\), choose permitted restorations \(R\):

\[
\min_R \mathcal L(M\lor R)
\]

subject to:

\[
\sum_i c_iR_i\leq B.
\]

Compare:

- Random restoration.
- Magnitude-ranked restoration.
- Gradient-ranked restoration.
- Diversity-aware restoration.
- Exact search for small examples.

Evaluate repair policies on held-out data rather than using evaluation labels to select restored coordinates.

---

## EN-ALG-46 — Rule Switch Observability

For latent rule \(R_t\), available history \(H_t\), and observations \(X_t\), calculate:

\[
A_R^*=
\mathbb E\left[
\max_rP(R_t=r\mid H_t,X_t)
\right].
\]

Compare:

- No-cue model.
- Explicit-cue model.
- Historical-context model.
- Oracle-rule model.

Detect duplicate rule functions and distinguish rule identification from correct output prediction.

---

## EN-ALG-47 — Probe Attribution Decomposition

Given performance \(A(M,P)\) for model \(M\) and probe condition \(P\):

\[
D=
[A(M_1,P_1)-A(M_1,P_0)]
-
[A(M_0,P_1)-A(M_0,P_0)].
\]

This difference-in-differences diagnostic separates differential probe sensitivity from baseline accuracy changes.

A causal interpretation requires additional design assumptions.

---

## EN-ALG-48 — Equal Performance Stress Gap

Given two models with comparable clean accuracy:

\[
|A_1(0)-A_2(0)|\leq\epsilon,
\]

define:

\[
G_{\mathrm{stress}}
=
\int_0^{s_{\max}}
|A_1(s)-A_2(s)|\,ds.
\]

The stress axis may represent:

- Noise.
- Temporal jitter.
- Channel removal.
- Token dropout.
- Context truncation.

This operationalizes the difference between clean performance and robustness.

---

# 10. Representation geometry and multiscale analysis

## EN-ALG-49 — Effective Rank Spectrum

For singular values \(\sigma_i\), define:

\[
p_i=\frac{\sigma_i}{\sum_j\sigma_j}.
\]

Entropy effective rank:

\[
r_{\mathrm{entropy}}
=
\exp\left(-\sum_i p_i\log p_i\right).
\]

Stable rank:

\[
r_{\mathrm{stable}}
=
\frac{\|X\|_F^2}{\|X\|_2^2}.
\]

Report separately:

- Algebraic rank.
- Numerical rank.
- Stable rank.
- Entropy effective rank.
- Participation ratio.

These quantities measure different aspects of representation complexity.

---

## EN-ALG-50 — Spectral Subspace Stability

For orthonormal subspace bases \(U,V\):

\[
D_{\mathrm{subspace}}
=
\|UU^\top-VV^\top\|_2.
\]

Evaluate sensitivity to:

- Recording noise.
- Bootstrap resampling.
- Subject exclusion.
- Checkpoint changes.
- Channel removal.

Report eigengaps alongside observed instability.

---

## EN-ALG-51 — Local-to-Global Gluing Audit

For overlapping recording windows with predictions \(f_i\):

\[
D_{\mathrm{overlap}}
=
\frac{
\sum_{i<j}
\sum_{t\in W_i\cap W_j}
w_{ijt}\|f_i(t)-f_j(t)\|^2
}{
\sum_{i<j}
\sum_{t\in W_i\cap W_j}w_{ijt}
}.
\]

### Integration target

`enter_neuro.sliding_window`

### Purpose

Identify disagreements concealed by averaging overlapping reconstructed windows.

Report missing overlap as insufficient evidence, not zero disagreement.

---

## EN-ALG-52 — Persistent Cycle Stability

Construct a filtration over latent trajectory points and compare first-dimensional persistence diagrams.

Suggested output:

\[
D_{\mathrm{cycle}}
=
d_B(\mathcal D_1,\mathcal D_2),
\]

where \(d_B\) is bottleneck distance.

Evaluate across:

- Resolution.
- Time window.
- Tokenization.
- Resampling.
- Noise controls.

Persistent cycles are geometrical descriptors and do not by themselves establish biological oscillators.

---

## EN-ALG-53 — Cross-Checkpoint Geometry Transport

Given matched representation matrices \(X,Y\), solve:

\[
R^*=
\arg\min_{R^\top R=I}\|XR-Y\|_F.
\]

For:

\[
X^\top Y=U\Sigma V^\top,
\]

the orthogonal solution is:

\[
R^*=UV^\top.
\]

Fit alignment on development samples and evaluate residuals on independent matched samples.

Discrete token IDs must not be treated as Euclidean coordinates without a declared embedding.

---

## EN-ALG-54 — Multiscale Geometry Commutator

Compare encoding after coarse-graining with coarse-graining after encoding:

\[
D_s=
\|E(C_s^X(X))-C_s^Z(E(X))\|.
\]

Here:

- \(E\) is the encoder.
- \(C_s^X\) is signal-space coarse-graining.
- \(C_s^Z\) is a compatible representation-space operation.

Large disagreement indicates that scale transformation changes the representation in ways not captured by the chosen representation-level aggregation.

---

## EN-ALG-55 — Representation Tail Budget

For normalized nonnegative spectral weights:

\[
T(k)=\sum_{i>k}p_i.
\]

Define the minimum retained dimension:

\[
k_{\min}(\epsilon)
=
\min\{k:T(k)\leq\epsilon\}.
\]

For squared singular-value weights, this relates directly to normalized truncated reconstruction error.

Do not automatically transfer special thermal-tail formulas into empirical neural spectra.

---

## EN-ALG-56 — Codebook Effective Capacity

For codebook \(j\), estimate token probabilities \(p_{jk}\).

Entropy:

\[
H_j=-\sum_kp_{jk}\log_2p_{jk}.
\]

Effective occupancy:

\[
K_{\mathrm{eff},j}=2^{H_j}.
\]

Normalized utilization:

\[
U_j=\frac{K_{\mathrm{eff},j}}{K_j}.
\]

For the documented eight codebooks of size 4,096:

\[
8\log_2(4096)=96
\]

is the nominal joint index capacity in bits per complete eight-codebook tuple.

It is not necessarily the empirical entropy, compressed storage cost, independent information, or biological information content.

For joint codebooks:

\[
\operatorname{TC}(Z_1,\ldots,Z_8)
=
\sum_{j=1}^{8}H(Z_j)-H(Z_1,\ldots,Z_8).
\]

Joint entropy estimation must account for sparse sampling and the extremely large joint alphabet.

---

# 11. Causal structure and multimodal inference

## EN-ALG-57 — Scheduled Ancestor Audit

**Priority:** P0  
**Source:** `Psy04-B`

Construct a directed acyclic graph:

\[
G=(V,E)
\]

representing the computational pipeline.

For prediction node \(v\), determine:

\[
\operatorname{Anc}(v).
\]

Detect whether ancestors include:

- Future observations.
- Held-out labels.
- Forbidden metadata.
- Training statistics fitted on validation data.
- Session identifiers.
- Information from overlapping test windows.

The graph identifies permitted or possible information paths. It does not prove actual causal influence.

---

## EN-ALG-58 — Observation Boundary Audit

Define an observation contract:

\[
\mathcal O=
(\text{inputs},\text{outputs},\text{memory},
\text{controls},\text{timing}).
\]

Evaluate whether two pipelines operate under the same information restrictions.

This prevents comparisons such as:

```text
Token-only model
versus
Raw-signal model with subject identity and future context
```

from being reported as representation-only comparisons.

---

## EN-ALG-59 — Multimodal Coupling Bounds

For known marginal distributions \(p,q\), construct feasible joint distributions:

\[
\Pi(p,q)=
\{\pi\geq0:\pi\mathbf1=p,\ \pi^\top\mathbf1=q\}.
\]

Given a linear target functional:

\[
F(\pi)=\sum_{ij}C_{ij}\pi_{ij},
\]

compute:

\[
F_{\min}=\min_{\pi\in\Pi(p,q)}F(\pi),
\]

\[
F_{\max}=\max_{\pi\in\Pi(p,q)}F(\pi).
\]

### Application

Assess what can be inferred when neural and behavioral modalities are available only as separate, unpaired cohorts.

Matching marginals alone cannot supply individual-level pairing.

---

## EN-ALG-60 — Cross-Modal Redundancy and Synergy

Define held-out predictive improvements relative to a baseline:

\[
G_A=R_0-R_A,
\]

\[
G_B=R_0-R_B,
\]

\[
G_{AB}=R_0-R_{AB}.
\]

Operational interaction:

\[
S_{AB}=G_{AB}-G_A-G_B.
\]

| Value | Operational interpretation |
|---|---|
| \(S_{AB}>0\) | Combined gain exceeds additive gains |
| \(S_{AB}<0\) | Overlap, redundancy, or model limitations |
| \(S_{AB}\approx0\) | Approximately additive performance |

This is a predictive interaction score, not a unique partial-information decomposition.

---

## EN-ALG-61 — Temporal Directionality Controls

Compare:

\[
Y_t\leftarrow X_{t-\tau}
\]

against:

- Reverse-time prediction.
- Circularly shifted observations.
- Matched autocorrelation surrogates.
- Common-driver controls.
- Future-input controls.

Report directional predictive evidence separately from causal identification.

---

## EN-ALG-62 — Population Overlap Audit

Estimate whether source-population conclusions are supported in a target population.

Given density ratio:

\[
w(x)=\frac{p_{\mathrm{target}}(x)}
{p_{\mathrm{source}}(x)},
\]

define:

\[
N_{\mathrm{eff}}
=
\frac{(\sum_iw_i)^2}{\sum_iw_i^2}.
\]

Report:

- Effective sample size.
- Unsupported regions.
- Extreme weights.
- Sensitivity to clipping.
- Conditional performance differences.

Overlap does not establish invariance of the conditional target mechanism.

---

## EN-ALG-63 — Mechanism Nonuniqueness Audit

Given candidate models \(M_1,\ldots,M_K\), construct an observationally acceptable set:

\[
\mathcal M_\epsilon
=
\{M_i:d(P_{M_i},P_{\mathrm{obs}})\leq\epsilon\}.
\]

For mechanism-dependent quantity \(T(M)\):

\[
D_{\mathcal M}
=
\max_{M_i,M_j\in\mathcal M_\epsilon}
|T(M_i)-T(M_j)|.
\]

A large diameter demonstrates ambiguity within the supplied candidate family.

A small diameter does not certify uniqueness outside that family.

---

## EN-ALG-64 — Matched Intervention Contrast

For matched computational interventions:

\[
\Delta=
\frac1n\sum_{i=1}^{n}
[Y_i(1)-Y_i(0)].
\]

Potential applications:

- Model component ablation.
- Token-group removal.
- Masking strategies.
- Checkpoint changes.
- Decoder architecture comparisons.

Use identical inputs, seeds where appropriate, and equivalent evaluation conditions.

---

# 12. Statistical reliability and uncertainty

## EN-ALG-65 — Hierarchical Exchangeability Audit

**Priority:** P0

Represent the data hierarchy:

```text
Dataset
└── Site
    └── Participant
        └── Session
            └── Trial
                └── Window
                    └── Token
```

Determine the appropriate independent unit for each scientific question.

### Required checks

- Train/test subject overlap.
- Shared recording overlap.
- Adjacent window contamination.
- Repeated stimulus identity.
- Duplicate samples.
- Fold-local preprocessing.
- Calibration group independence.

Repeated examples must not automatically be treated as independent observations.

---

## EN-ALG-66 — Cluster Effective Sample Size

For equal-sized clusters with \(m\) observations and intraclass correlation \(\rho\):

\[
N_{\mathrm{eff}}
=
\frac{N}{1+(m-1)\rho}.
\]

### Example

Suppose:

- 100 participants.
- 1,000 windows per participant.
- 100,000 total windows.
- Within-participant correlation \(0.2\).

Then:

\[
N_{\mathrm{eff}}
=
\frac{100000}{1+999(0.2)}
\approx498.
\]

This is an illustrative design-effect approximation, not a replacement for participant-level inference.

---

## EN-ALG-67 — Missingness Sensitivity Envelope

For bounded target \(Y\in[a,b]\), missing fraction \(p\), and observed mean \(\mu_{\mathrm{obs}}\):

\[
\mu_{\min}
=
(1-p)\mu_{\mathrm{obs}}+pa,
\]

\[
\mu_{\max}
=
(1-p)\mu_{\mathrm{obs}}+pb.
\]

This gives a worst-case mean interval without assuming missing values are representative.

Extend to:

- Missing electrodes.
- Missing behavioral labels.
- Missing modalities.
- Excluded participants.
- Recording-quality filters.

---

## EN-ALG-68 — Groupwise Calibration Shift

For group \(g\), define:

\[
\operatorname{ECE}_g
=
\sum_b
\frac{n_{gb}}{n_g}
\left|
\operatorname{acc}_{gb}
-
\operatorname{conf}_{gb}
\right|.
\]

Report:

- Overall ECE.
- Group-specific ECE.
- Worst-group calibration.
- Brier score.
- Calibration slope.
- Bin sensitivity.
- Group sample counts.

Small groups should receive uncertainty intervals or an insufficient-support status.

---

## EN-ALG-69 — Polynomial Drift Annihilator

Generalize existing ABBA cancellation to irregularly spaced observations.

Let measurement times be \(t_i\), experimental contrast \(s_i\), and polynomial drift degree \(p\).

Find weights satisfying:

\[
\sum_iw_it_i^k=0,
\qquad k=0,\ldots,p,
\]

and:

\[
\sum_iw_is_i=1.
\]

Minimize variance:

\[
\min_w w^\top\Sigma w.
\]

If:

\[
A=
\begin{bmatrix}
1&t_1&\cdots&t_1^p&s_1\\
1&t_2&\cdots&t_2^p&s_2\\
\vdots&\vdots&&\vdots&\vdots
\end{bmatrix},
\]

then under positive-definite covariance and full constraint rank:

\[
w=
\Sigma^{-1}A
(A^\top\Sigma^{-1}A)^{-1}b,
\]

with:

\[
b=(0,\ldots,0,1)^\top.
\]

This generalizes constant and linear cancellation without assuming equally spaced measurements.

---

## EN-ALG-70 — Sequential Evidence Portfolio

Given valid nonnegative e-processes \(E_t^{(j)}\) under a common null and fixed nonnegative weights summing to one:

\[
E_t=\sum_jw_jE_t^{(j)}.
\]

Then the mixture can be monitored using:

\[
E_t\geq\frac1\alpha.
\]

Requirements:

- Each component must satisfy the appropriate sequential validity conditions.
- Arbitrarily multiplying dependent e-values is prohibited.
- Adaptive weighting requires a separately valid construction.
- Multiple scientific hypotheses require an explicit multiplicity strategy.

---

## EN-ALG-71 — Nested Uncertainty Propagation

Propagate uncertainty from:

1. Participant sampling.
2. Session selection.
3. Window extraction.
4. Representation estimation.
5. Decoder fitting.
6. Hyperparameter selection.
7. Calibration.
8. Final metric evaluation.

Use nested grouped resampling.

```text
Outer participant resampling
    └── Inner model-selection resampling
        └── Calibration split
            └── Final held-out evaluation
```

Report variance components where the design supports their separation.

---

## EN-ALG-72 — Replication Consistency Audit

Given independent cohort estimates \(\hat\theta_k\) with standard errors \(s_k\):

\[
w_k=\frac1{s_k^2}.
\]

Fixed-effect summary:

\[
\hat\theta=
\frac{\sum_kw_k\hat\theta_k}{\sum_kw_k}.
\]

Heterogeneity statistic:

\[
Q=
\sum_kw_k(\hat\theta_k-\hat\theta)^2.
\]

Replication reports should include:

- Effect direction.
- Magnitude.
- Uncertainty.
- Heterogeneity.
- Population differences.
- Protocol differences.
- Independence of datasets.

Do not automatically aggregate studies with incompatible estimands.

---

# 13. Original algorithm proposals

The following eight designs are proposed specifically for the `enter-neuro` ecosystem. They combine familiar mathematical techniques with the repository's observation and evidence conventions.

---

## EN-ALG-73 — Neural Fibre Resolution Engine

**Acronym:** NFRE  
**Priority:** P0  
**Provenance:** `ORIGINAL_PROPOSAL`

### 13.1.1 Motivation

Existing ambiguity diagnostics can identify that multiple neural conditions produce the same token representation.

NFRE goes further by asking:

> Which additional measurements would most efficiently resolve these ambiguities, including when individual measurements fail?

### 13.1.2 Mathematical construction

For each unresolved pair \(u\), define:

- \(w_u\): task importance.
- \(r_u\): required number of independent measurement distinctions.
- \(a_{uj}\): whether measurement \(j\) separates pair \(u\).
- \(c_j\): measurement cost.

Define:

\[
F(S)=
\sum_{u\in U}
w_u
\min\left(
1,
\frac{\sum_{j\in S}a_{uj}}{r_u}
\right).
\]

Choose measurements:

\[
\max_{S}F(S)
\]

subject to:

\[
\sum_{j\in S}c_j\leq B.
\]

### 13.1.3 Novel repository-level feature

Unlike ordinary single-coverage selection, NFRE can request multiple distinct separating observations for important ambiguities.

For example:

```text
Ambiguity A requires one distinguishing measurement.
Ambiguity B requires two redundant distinguishing measurements.
Ambiguity C requires three distinguishing measurements.
```

Distinct measurements do not imply statistically independent evidence. If robustness to a shared failure mechanism is required, measurement failure groups must be modeled explicitly.

### 13.1.4 Output

```json
{
  "algorithm_id": "EN-ALG-73",
  "status": "PARTIAL_RESOLUTION",
  "initial_ambiguity_count": 400,
  "fully_resolved_count": 315,
  "partially_resolved_count": 55,
  "unresolved_count": 30,
  "weighted_resolution": 0.86,
  "selected_measurements": [
    "temporal_context",
    "channel_block_4",
    "additional_codebook"
  ],
  "optimality_certified": false,
  "population_identifiability_certified": false
}
```

*Illustrative output only.*

---

## EN-ALG-74 — Token Information Survival Atlas

**Acronym:** TISA  
**Priority:** P0

### Objective

Measure the predictive information retained through every transformation in a neural pipeline.

### Representation chain

\[
X_{\mathrm{raw}}
\rightarrow
X_{\mathrm{normalized}}
\rightarrow
Z_{\mathrm{continuous}}
\rightarrow
Z_{\mathrm{PQ}}
\rightarrow
Z_{\mathrm{pooled}}
\rightarrow
\hat Y.
\]

For each representation \(Z_k\) and task \(j\), define the held-out predictive gain:

\[
G_{kj}=R_{0j}-R_{kj}.
\]

When baseline raw-signal gain is meaningfully positive:

\[
S_{kj}
=
\frac{G_{kj}}{G_{\mathrm{raw},j}}.
\]

### Example atlas

| Target | Raw | Continuous | PQ tokens | Pooled |
|---|---:|---:|---:|---:|
| Stimulus class | 1.00 | 0.98 | 0.92 | 0.86 |
| Movement direction | 1.00 | 0.96 | 0.84 | 0.72 |
| Temporal phase | 1.00 | 0.91 | 0.61 | 0.22 |
| Session identity | 1.00 | 0.88 | 0.79 | 0.65 |
| Background noise | 1.00 | 0.60 | 0.21 | 0.05 |

*Hypothetical values, not experimental findings.*

### Important property

Values may exceed one or become negative because they describe finite-decoder predictive gains, not exact information-theoretic retention.

Report raw scores and uncertainty alongside ratios.

---

## EN-ALG-75 — Counterfactual Codebook Ablation

**Acronym:** CCA  
**Priority:** P1

For eight codebooks, the complete subset lattice contains:

\[
2^8=256
\]

subsets.

This makes exhaustive codebook subset evaluation a realistic option for appropriately sized benchmark models.

Let:

\[
v(S)=
\text{held-out predictive score using codebooks }S.
\]

Compute exact Shapley contributions:

\[
\phi_i=
\sum_{S\subseteq N\setminus\{i\}}
\frac{|S|!(n-|S|-1)!}{n!}
[v(S\cup\{i\})-v(S)].
\]

### Outputs

- Individual codebook contribution.
- Pairwise interactions.
- Minimum sufficient codebook subset under a declared score tolerance.
- Redundancy profile.
- Task-specific sensitivity.
- Cross-cohort stability.

### Two evaluation modes

```text
FIXED_DECODER_ABLATION
REFITTED_DECODER_SUBSET
```

These answer different questions and must not be pooled.

---

## EN-ALG-76 — Cross-Scale Observability Frontier

**Acronym:** CSOF  
**Priority:** P1

### Objective

Identify the smallest representation that retains acceptable observable performance.

For configuration \(q\), compute:

\[
V(q)=
(
\text{risk},
\text{ambiguity},
\text{storage},
\text{latency},
\text{instability}
).
\]

Identify nondominated configurations.

Configuration \(q_1\) dominates \(q_2\) if:

\[
V_i(q_1)\leq V_i(q_2)
\quad\forall i
\]

with strict inequality for at least one component.

### Configuration dimensions

- Number of channels.
- Temporal resolution.
- Number of codebooks.
- Number of retained tokens.
- Context duration.
- Encoder checkpoint.
- Embedding dimensionality.

Do not collapse the entire frontier into one score unless decision weights are explicitly declared.

---

## EN-ALG-77 — Neural Evidence Transport Matrix

**Acronym:** NETM  
**Priority:** P1

For source population \(i\) and target population \(j\), define:

\[
T_{ij}
=
\operatorname{Score}(M_i,D_j).
\]

Define target-relative transfer gap:

\[
G_{ij}=T_{jj}-T_{ij}.
\]

### Example matrix

| Train → Test | Cohort A | Cohort B | Cohort C |
|---|---:|---:|---:|
| Cohort A | 0.88 | 0.74 | 0.63 |
| Cohort B | 0.77 | 0.90 | 0.69 |
| Cohort C | 0.68 | 0.72 | 0.85 |

*Hypothetical performance values.*

### Extensions

- Cross-subject transport.
- Cross-session transport.
- Cross-site transport.
- Cross-checkpoint transport.
- Cross-species representation comparisons.

Prevent direct comparisons when tasks, label definitions, or representation interfaces are incompatible.

---

## EN-ALG-78 — Ambiguity-Aware Selective Decoder

**Acronym:** AASD  
**Priority:** P0

### Objective

Abstain when the representation is ambiguous, even if the decoder reports high confidence.

Define uncertainty features:

- \(u_{\mathrm{pred}}\): predictive uncertainty.
- \(u_{\mathrm{fibre}}\): observational ambiguity.
- \(u_{\mathrm{shift}}\): population shift.
- \(u_{\mathrm{missing}}\): missingness.
- \(u_{\mathrm{stability}}\): perturbation sensitivity.

Construct:

\[
U(x)=
\sum_jw_ju_j(x).
\]

Predict only when:

\[
U(x)\leq\tau.
\]

Otherwise return:

```text
ABSTAIN
```

### Calibration

All weights, transformations, and thresholds must be selected on training or calibration data.

The final evaluation should report:

\[
\operatorname{Coverage}(\tau)
=
P(U(X)\leq\tau),
\]

and:

\[
\operatorname{SelectiveRisk}(\tau)
=
\mathbb E[
\ell(Y,\hat Y)
\mid U(X)\leq\tau
].
\]

An uncertainty score alone does not establish valid conformal coverage.

---

## EN-ALG-79 — Counterexample-Guided Neural Audit

**Acronym:** CGNA  
**Priority:** P0

### Objective

Replace one-sided confirmation of representation quality with systematic attempts to falsify explicit scientific and computational claims.

### Claim examples

```text
C1: Representation is invariant to permitted gain changes.
C2: Target remains recoverable after quantization.
C3: Removal of one codebook has negligible impact.
C4: Model transfers across recording sessions.
C5: Decoder uses no future observations.
C6: The chosen target is uniquely determined by the supplied representation.
```

### General formulation

For a declared admissible transformation set \(\mathcal G\):

\[
V(x,g)=
d(f(x),f(gx)).
\]

Search for:

\[
V_{\max}=
\sup_{x\in\mathcal X,\ g\in\mathcal G}
V(x,g).
\]

For an approximate invariance claim, a valid counterexample is:

\[
V(x,g)>\epsilon.
\]

### Result types

```text
COUNTEREXAMPLE_FOUND
NO_COUNTEREXAMPLE_FOUND
EXHAUSTIVE_FINITE_PASS
CERTIFIED_BOUND
INVALID_TEST_DOMAIN
INSUFFICIENT_EVIDENCE
```

`NO_COUNTEREXAMPLE_FOUND` must never automatically become `CERTIFIED_BOUND`.

---

## EN-ALG-80 — ENTER Neural Evidence Compiler

**Acronym:** ENEC  
**Priority:** P0

### Objective

Compile outputs from all other algorithms into a structured, machine-readable evidence package.

### Evidence dimensions

\[
E=
(I,R,G,C,U,P),
\]

where:

- \(I\): identifiability.
- \(R\): robustness.
- \(G\): generalization.
- \(C\): calibration.
- \(U\): uncertainty quality.
- \(P\): provenance completeness.

Each dimension receives an independent status:

```text
NOT_EVALUATED
INSUFFICIENT_EVIDENCE
FAILED
PARTIAL
PASSED_DECLARED_TEST
CERTIFIED_UNDER_ASSUMPTIONS
```

### Mandatory gates

```python
MANDATORY_GATES = (
    "observation_contract",
    "group_independence",
    "target_definition",
    "calibration_integrity",
    "uncertainty_reporting",
    "source_provenance",
)
```

A failed mandatory gate prevents an unrestricted positive conclusion.

The compiler must preserve individual failures rather than compensate for them using a weighted average.

---

# 14. Flagship integrated algorithm

## ENTER-NFRE-X

### Neural Fibre Resolution and Evidence Optimization

This combines:

```text
EN-ALG-02  Observational ambiguity
EN-ALG-25  Measurement selection
EN-ALG-26  Nullspace defect
EN-ALG-27  Conditional refinement
EN-ALG-33  Accessible memory
EN-ALG-56  Codebook capacity
EN-ALG-65  Hierarchical independence
EN-ALG-73  Fibre resolution
EN-ALG-74  Information survival
EN-ALG-78  Selective decoding
EN-ALG-79  Counterexample audit
EN-ALG-80  Evidence compilation
```

## 14.1 Unified optimization problem

Let:

- \(S\): selected observations.
- \(q\): representation configuration.
- \(f\): decoder.
- \(a(x)\): acceptance function.

Define an empirical objective:

\[
\min_{S,q,f,a}
\left[
\lambda_1R_{\mathrm{accepted}}
+
\lambda_2D_{\mathrm{fibre}}
+
\lambda_3D_{\mathrm{shift}}
+
\lambda_4D_{\mathrm{stress}}
+
\lambda_5C(S,q)
\right].
\]

Subject to:

\[
P(a(X)=1)\geq\gamma,
\]

\[
C(S,q)\leq B,
\]

and declared observation restrictions.

The objective weights must be specified before final evaluation, and the terms require compatible normalization.

## 14.2 Integrated workflow

```mermaid
flowchart TD
    A[Neural recording] --> B[Observation contract]
    B --> C[Hierarchical split audit]
    C --> D[BrainToken representation]
    D --> E[Information survival atlas]
    E --> F[Observational fibre detection]
    F --> G[Nullspace and ambiguity analysis]
    G --> H[Additional observable selection]
    H --> I[Decoder training]
    I --> J[Independent calibration]
    J --> K[Selective decoding]
    K --> L[Stress and transfer tests]
    L --> M[Counterexample search]
    M --> N[Evidence compiler]
    N --> O[ENTER-KIS evidence artifact]
```

## 14.3 Scientific questions enabled

The integrated system could evaluate:

1. Which behavioral targets remain recoverable after quantization?
2. Which targets require continuous representations?
3. Which codebooks contain redundant predictive information?
4. Which measurements contribute complementary information?
5. Which neural tasks remain ambiguous even with accurate decoding?
6. Which additional observations reduce ambiguity most efficiently?
7. Which apparent successes depend on participant identity?
8. Which findings survive independent evaluation?
9. When should a decoder abstain?
10. Which scientific conclusions remain unsupported?

---

# 15. Reference Python implementation

The following is proposed reference code for the central ambiguity-resolution algorithms. It has not been executed or integrated into the repository.

## 15.1 `extended/observability.py`

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class NullspaceAudit:
    observation_rank: int
    nullity: int
    absolute_defect: float
    relative_defect: float
    tolerance: float
    numerically_resolved: bool


def joint_nullspace_defect(
    A: np.ndarray,
    B: np.ndarray,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> NullspaceAudit:
    """
    EN-ALG-26.

    Evaluate target visibility under a declared linear
    observation system.

    This is a numerical diagnostic, not an exact proof.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be matrices")

    if A.shape[1] != B.shape[1]:
        raise ValueError("Incompatible state dimensions")

    if min(A.shape) == 0 or min(B.shape) == 0:
        raise ValueError("Empty matrices are unsupported")

    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError("Non-finite matrix entries")

    if (
        not np.isfinite(rtol)
        or not np.isfinite(atol)
        or rtol < 0
        or atol < 0
    ):
        raise ValueError("Invalid tolerances")

    _, singular_values, vh = np.linalg.svd(
        A,
        full_matrices=True,
    )

    cutoff = max(atol, rtol * singular_values[0])
    rank = int(np.count_nonzero(singular_values > cutoff))

    null_basis = vh[rank:].T

    if null_basis.shape[1] == 0:
        defect = 0.0
    else:
        defect = float(
            np.linalg.norm(B @ null_basis, ord=2)
        )

    target_norm = float(np.linalg.norm(B, ord=2))

    relative = (
        defect / target_norm
        if target_norm > 0
        else 0.0
    )

    tolerance = atol + rtol * target_norm

    return NullspaceAudit(
        observation_rank=rank,
        nullity=A.shape[1] - rank,
        absolute_defect=defect,
        relative_defect=relative,
        tolerance=tolerance,
        numerically_resolved=defect <= tolerance,
    )
```

---

## 15.2 `extended/fibre_resolution.py`

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FibreResolutionResult:
    selected: tuple[int, ...]
    total_cost: float
    weighted_resolution: float
    fully_resolved: int
    partially_resolved: int
    unresolved: int
    coverage_count: tuple[int, ...]
    optimality_certified: bool = False
    population_identifiability_certified: bool = False


def neural_fibre_resolution_engine(
    separation: np.ndarray,
    costs: np.ndarray,
    *,
    budget: float,
    weights: np.ndarray | None = None,
    required: np.ndarray | None = None,
) -> FibreResolutionResult:
    """
    EN-ALG-73.

    Greedy weighted multicoverage for a finite collection
    of unresolved observation pairs.

    separation[u, j] indicates whether measurement j
    distinguishes pair u.

    This implementation does not certify global optimality.
    """

    raw = np.asarray(separation)

    if raw.ndim != 2:
        raise ValueError("separation must be a matrix")

    if not np.isin(raw, [0, 1]).all():
        raise ValueError("separation must be binary")

    A = raw.astype(bool)
    n_pairs, n_measurements = A.shape

    costs = np.asarray(costs, dtype=float)

    if costs.shape != (n_measurements,):
        raise ValueError("Invalid cost vector")

    if not np.isfinite(costs).all() or np.any(costs <= 0):
        raise ValueError("Costs must be finite and positive")

    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Invalid budget")

    if weights is None:
        weights = np.ones(n_pairs, dtype=float)

    weights = np.asarray(weights, dtype=float)

    if weights.shape != (n_pairs,):
        raise ValueError("Invalid weights")

    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Invalid weights")

    if n_pairs and weights.sum() <= 0:
        raise ValueError("At least one positive weight required")

    if required is None:
        required = np.ones(n_pairs, dtype=int)

    required = np.asarray(required, dtype=float)

    if required.shape != (n_pairs,):
        raise ValueError("Invalid requirements")

    if (
        not np.isfinite(required).all()
        or np.any(required < 1)
        or np.any(required != np.floor(required))
    ):
        raise ValueError("Requirements must be positive integers")

    coverage = np.zeros(n_pairs, dtype=int)
    selected: list[int] = []
    remaining = set(range(n_measurements))
    spent = 0.0

    while remaining:
        best_index = None
        best_ratio = 0.0

        current = np.minimum(
            coverage / required,
            1.0,
        )

        for j in sorted(remaining):
            if spent + costs[j] > budget:
                continue

            proposed = coverage + A[:, j].astype(int)

            next_coverage = np.minimum(
                proposed / required,
                1.0,
            )

            gain = float(
                np.dot(weights, next_coverage - current)
            )

            ratio = gain / costs[j]

            if ratio > best_ratio:
                best_ratio = ratio
                best_index = j

        if best_index is None:
            break

        selected.append(best_index)
        remaining.remove(best_index)

        coverage += A[:, best_index].astype(int)
        spent += float(costs[best_index])

    fraction = np.minimum(coverage / required, 1.0)

    resolution = (
        float(np.dot(weights, fraction) / weights.sum())
        if n_pairs
        else 1.0
    )

    return FibreResolutionResult(
        selected=tuple(selected),
        total_cost=spent,
        weighted_resolution=resolution,
        fully_resolved=int(np.sum(coverage >= required)),
        partially_resolved=int(
            np.sum((coverage > 0) & (coverage < required))
        ),
        unresolved=int(np.sum(coverage == 0)),
        coverage_count=tuple(int(v) for v in coverage),
    )
```

---

## 15.3 Example NFRE execution

```python
import numpy as np

separation = np.array([
    [1, 0, 1, 0],
    [1, 1, 0, 0],
    [0, 1, 1, 0],
    [0, 0, 1, 1],
    [0, 1, 0, 1],
])

costs = np.array([1.0, 1.0, 2.0, 1.0])

result = neural_fibre_resolution_engine(
    separation,
    costs,
    budget=3.0,
)

print(result)
```

The greedy procedure should select measurement 1 first, followed by measurements 0 and 3 under the specified deterministic tie-breaking rule, resolving all five pairs.

This is a manually derived expected result, not an execution log.

---

## 15.4 `extended/capacity.py`

```python
from __future__ import annotations

import numpy as np


def codebook_effective_capacity(
    token_ids: np.ndarray,
    *,
    codebook_size: int = 4096,
) -> dict:
    """
    EN-ALG-56.

    Empirical entropy and occupancy for a single codebook.
    """

    ids = np.asarray(token_ids)

    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("Expected a non-empty ID vector")

    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Token IDs must be integers")

    if (
        isinstance(codebook_size, bool)
        or not isinstance(codebook_size, (int, np.integer))
        or codebook_size < 1
    ):
        raise ValueError("Invalid codebook size")

    if np.any(ids < 0) or np.any(ids >= codebook_size):
        raise ValueError("Token ID outside codebook")

    counts = np.bincount(
        ids.astype(np.int64),
        minlength=codebook_size,
    )

    probabilities = counts / counts.sum()
    probabilities = probabilities[probabilities > 0]

    entropy_bits = float(
        -np.sum(probabilities * np.log2(probabilities))
    )

    effective_entries = float(2.0 ** entropy_bits)

    return {
        "sample_count": int(ids.size),
        "codebook_size": int(codebook_size),
        "observed_entries": int(np.count_nonzero(counts)),
        "entropy_bits": entropy_bits,
        "effective_entries": effective_entries,
        "effective_utilization": (
            effective_entries / codebook_size
        ),
        "estimator": "empirical_plugin",
        "bias_corrected": False,
    }
```

---

## 15.5 `extended/drift.py`

```python
from __future__ import annotations

import numpy as np


def polynomial_drift_annihilator(
    times: np.ndarray,
    contrast: np.ndarray,
    *,
    degree: int = 1,
    covariance: np.ndarray | None = None,
) -> np.ndarray:
    """
    EN-ALG-69.

    Construct minimum-variance contrast weights that
    cancel polynomial drift up to the requested degree.
    """

    times = np.asarray(times, dtype=float)
    contrast = np.asarray(contrast, dtype=float)

    if times.ndim != 1 or times.shape != contrast.shape:
        raise ValueError("Invalid time or contrast shape")

    if (
        not np.isfinite(times).all()
        or not np.isfinite(contrast).all()
    ):
        raise ValueError("Non-finite inputs")

    if (
        not isinstance(degree, (int, np.integer))
        or degree < 0
    ):
        raise ValueError("Invalid polynomial degree")

    n = times.size

    if n < degree + 2:
        raise ValueError("Insufficient observations")

    centered = times - times.mean()
    scale = np.max(np.abs(centered))

    if scale > 0:
        centered = centered / scale

    polynomial = np.vander(
        centered,
        N=degree + 1,
        increasing=True,
    )

    A = np.column_stack([polynomial, contrast])

    if np.linalg.matrix_rank(A) < A.shape[1]:
        raise ValueError("Contrast confounded with drift")

    if covariance is None:
        covariance = np.eye(n)

    covariance = np.asarray(covariance, dtype=float)

    if covariance.shape != (n, n):
        raise ValueError("Invalid covariance shape")

    if (
        not np.isfinite(covariance).all()
        or not np.allclose(covariance, covariance.T)
    ):
        raise ValueError("Invalid covariance")

    np.linalg.cholesky(covariance)

    b = np.zeros(degree + 2)
    b[-1] = 1.0

    inverse_weighted_A = np.linalg.solve(
        covariance,
        A,
    )

    gram = A.T @ inverse_weighted_A

    weights = inverse_weighted_A @ np.linalg.solve(
        gram,
        b,
    )

    if not np.allclose(A.T @ weights, b):
        raise ArithmeticError("Drift constraints not satisfied")

    return weights
```

For equally spaced ABBA observations encoded as:

```python
times = np.array([0, 1, 2, 3])
contrast = np.array([1, -1, -1, 1])
```

the expected minimum-norm weights are:

\[
w=\frac14(1,-1,-1,1).
\]

---

# 16. Repository architecture

## 16.1 Proposed directory structure

```text
enter-neuro/
├── README.md
├── CHANGELOG.md
├── CITATION.cff
├── compatibility.toml
├── pyproject.toml
│
├── docs/
│   ├── ENTER_NEURO_EXTENDED_ALGORITHMIC_SUITE_v0.3.0.md
│   ├── mathematical_transfer_policy.md
│   ├── observability.md
│   ├── memory_and_access.md
│   ├── representation_geometry.md
│   ├── evidence_compiler.md
│   └── validation_protocol.md
│
├── src/
│   └── enter_neuro/
│       ├── grok_algorithms.py
│       ├── calibration.py
│       ├── sliding_window.py
│       │
│       └── extended/
│           ├── __init__.py
│           ├── contracts.py
│           ├── observability.py
│           ├── fibre_resolution.py
│           ├── memory.py
│           ├── recurrent.py
│           ├── resilience.py
│           ├── geometry.py
│           ├── capacity.py
│           ├── multimodal.py
│           ├── drift.py
│           ├── uncertainty.py
│           ├── survival_atlas.py
│           ├── selective_decoder.py
│           ├── counterexamples.py
│           ├── evidence.py
│           └── registry.py
│
├── registries/
│   ├── extended_algorithms.json
│   ├── manuscript_sources.json
│   ├── observation_contracts.json
│   └── evidence_statuses.json
│
├── schemas/
│   ├── extended_algorithm.schema.json
│   ├── observation_contract.schema.json
│   ├── fibre_resolution.schema.json
│   └── evidence_artifact.schema.json
│
├── examples/
│   ├── minimal_observable_supply.py
│   ├── joint_nullspace.py
│   ├── delayed_query.py
│   ├── codebook_ablation.py
│   ├── information_survival_atlas.py
│   └── integrated_evidence_demo.py
│
└── tests/
    └── extended/
        ├── test_observability.py
        ├── test_fibre_resolution.py
        ├── test_memory.py
        ├── test_recurrent.py
        ├── test_geometry.py
        ├── test_capacity.py
        ├── test_drift.py
        ├── test_uncertainty.py
        └── test_evidence.py
```

## 16.2 Proposed CLI

These commands are interface proposals, not existing verified commands.

```bash
enter-neuro algorithms --extended

enter-neuro manuscript-map

enter-neuro observability-audit

enter-neuro fibre-resolution

enter-neuro memory-audit

enter-neuro capacity-audit

enter-neuro survival-atlas

enter-neuro codebook-ablation

enter-neuro drift-audit

enter-neuro transfer-matrix

enter-neuro selective-risk

enter-neuro counterexample-audit

enter-neuro evidence-compile

enter-neuro extended-demo
```

---

# 17. Machine-readable registry

## 17.1 Example algorithm record

```json
{
  "algorithm_id": "EN-ALG-73",
  "name": "Neural Fibre Resolution Engine",
  "short_name": "NFRE",
  "version": "0.1.0-proposed",
  "module": "enter_neuro.extended.fibre_resolution",
  "function": "neural_fibre_resolution_engine",
  "status": "REFERENCE_CODE_UNEXECUTED",
  "provenance_class": "ORIGINAL_PROPOSAL",
  "documentary_sources": [
    {
      "author": "Ngo Cheung",
      "manuscript": "Coeff-Supply-A",
      "version": 2,
      "role": "DOCUMENTARY_ANALOGY"
    },
    {
      "author": "Ngo Cheung",
      "manuscript": "Big-Obs-Fibre-A",
      "version": 2,
      "role": "DOCUMENTARY_ANALOGY"
    },
    {
      "author": "Ngo Cheung",
      "manuscript": "Fibre-Res-A",
      "version": 2,
      "role": "DOCUMENTARY_ANALOGY"
    }
  ],
  "inputs": [
    "separation",
    "costs",
    "budget",
    "weights",
    "required"
  ],
  "outputs": [
    "selected",
    "weighted_resolution",
    "fully_resolved",
    "partially_resolved",
    "unresolved",
    "coverage_count"
  ],
  "assumptions": [
    "finite_declared_candidate_set",
    "declared_separation_thresholds",
    "positive_measurement_costs",
    "independent_final_evaluation"
  ],
  "limitations": [
    "greedy_solution_not_necessarily_optimal",
    "finite_sample_resolution_only",
    "distinct_measurements_not_necessarily_independent"
  ],
  "transfer_status": "ANALOGY_DECLARED",
  "is_premise": false,
  "BAR_INCREMENT": 0,
  "host_c_created": false,
  "cortical_register_bar": "0/3",
  "time_machine_bar": "0/3",
  "independent_replication": false,
  "mathematical_novelty_verified": false
}
```

## 17.2 Standardized result envelope

```json
{
  "artifact_type": "ENTER_NEURO_ALGORITHM_RESULT",
  "schema_version": "0.3.0-proposed",
  "algorithm_id": "EN-ALG-26",
  "execution_status": "NOT_EXECUTED",
  "dataset": null,
  "model": null,
  "observation_contract": null,
  "parameters": {},
  "results": {},
  "uncertainty": {},
  "assumptions": [],
  "limitations": [],
  "counterexamples": [],
  "provenance": {},
  "evidence": {
    "identifiability": "NOT_EVALUATED",
    "robustness": "NOT_EVALUATED",
    "generalization": "NOT_EVALUATED",
    "calibration": "NOT_EVALUATED"
  },
  "transfer_status": "ANALOGY_DECLARED",
  "is_premise": false,
  "BAR_INCREMENT": 0
}
```

---

# 18. Experimental validation

## 18.1 Synthetic benchmark suite

| Benchmark | Controlled condition | Expected diagnostic |
|---|---|---|
| SYN-01 | Identity observation | Zero nullspace defect |
| SYN-02 | Hidden target coordinate | Positive nullspace defect |
| SYN-03 | Duplicate observables | No additional resolution |
| SYN-04 | Complementary observables | Reduced ambiguity |
| SYN-05 | Unobservable task variable | Nonzero irreducible error |
| SYN-06 | Uniform token distribution | Maximum empirical entropy with balanced counts |
| SYN-07 | Single-token collapse | Zero token entropy |
| SYN-08 | Constant drift | Exact cancellation |
| SYN-09 | Linear drift | Exact cancellation |
| SYN-10 | Quadratic drift | Cancellation with sufficient design rank |
| SYN-11 | Persistent decoder state | Reset-sensitive performance |
| SYN-12 | Duplicate participants | Independence violation |
| SYN-13 | Hidden rule | Task-dependent ceiling |
| SYN-14 | Uniform two-bit query | Restricted-memory benchmark |
| SYN-15 | Identical latent subspaces | Zero projector distance |
| SYN-16 | Rotated equivalent representation | Recoverable orthogonal alignment |
| SYN-17 | Missing observations | Wider uncertainty envelope |
| SYN-18 | Unsupported target population | Poor overlap diagnostics |
| SYN-19 | Equivalent mechanisms | Mechanism ambiguity |
| SYN-20 | Exhaustive finite transformation set | Finite-domain invariance verdict |

## 18.2 Proposed real-data experiment matrix

Subject to dataset access, consent, licensing, and compatibility.

| Experiment | Data type | Primary algorithms |
|---|---|---|
| EXP-01 | EEG | 25, 26, 37, 73 |
| EXP-02 | High-density neural recording | 40, 51, 56 |
| EXP-03 | Behavioral time series | 28, 35, 39 |
| EXP-04 | Multimodal neural recordings | 27, 59, 60 |
| EXP-05 | Longitudinal sessions | 65, 66, 69 |
| EXP-06 | Cross-cohort evaluation | 62, 68, 77 |
| EXP-07 | BrainToken codebooks | 56, 74, 75 |
| EXP-08 | Representation geometry | 49, 50, 53, 54 |
| EXP-09 | Computational network stress | 41–48 |
| EXP-10 | Integrated evidence compilation | 73–80 |

## 18.3 Evaluation metrics

### Predictive metrics

- Balanced accuracy.
- AUROC.
- Average precision.
- Brier score.
- Mean absolute error.
- Held-out \(R^2\).

### Identifiability metrics

- Fibre diameter.
- Nullspace defect.
- Ambiguity reduction.
- Number of unresolved pairs.
- Required observable cost.

### Representation metrics

- Codebook entropy.
- Effective occupancy.
- Effective rank.
- Subspace distance.
- Cross-scale disagreement.

### Reliability metrics

- Grouped coverage.
- Selective risk.
- Calibration error.
- Effective sample size.
- Replication consistency.

---

# 19. Testing requirements

## 19.1 Minimum property tests

```python
import numpy as np


def test_complete_observation():
    A = np.eye(3)
    B = np.array([[1.0, 2.0, 3.0]])

    result = joint_nullspace_defect(A, B)

    assert result.nullity == 0
    assert result.absolute_defect == 0.0
    assert result.numerically_resolved


def test_invisible_target():
    A = np.array([[1.0, 0.0]])
    B = np.array([[0.0, 1.0]])

    result = joint_nullspace_defect(A, B)

    assert np.isclose(result.absolute_defect, 1.0)
    assert not result.numerically_resolved


def test_collapsed_codebook():
    ids = np.zeros(100, dtype=int)

    result = codebook_effective_capacity(ids)

    assert np.isclose(result["entropy_bits"], 0.0)
    assert np.isclose(result["effective_entries"], 1.0)


def test_uniform_codebook():
    ids = np.arange(4096, dtype=int)

    result = codebook_effective_capacity(ids)

    assert np.isclose(result["entropy_bits"], 12.0)
    assert np.isclose(result["effective_utilization"], 1.0)


def test_abba_drift_cancellation():
    t = np.arange(4, dtype=float)
    s = np.array([1.0, -1.0, -1.0, 1.0])

    w = polynomial_drift_annihilator(t, s)

    assert np.isclose(w.sum(), 0.0)
    assert np.isclose(w @ t, 0.0)
    assert np.isclose(w @ s, 1.0)


def test_fibre_resolution():
    A = np.array([
        [1, 0],
        [0, 1],
    ])

    result = neural_fibre_resolution_engine(
        A,
        np.ones(2),
        budget=2.0,
    )

    assert result.fully_resolved == 2
    assert result.unresolved == 0
    assert result.weighted_resolution == 1.0
    assert not result.optimality_certified
```

These are proposed tests. They require imports from the implemented modules and have not been run.

## 19.2 Required test categories

```text
UNIT_TEST
PROPERTY_TEST
NUMERICAL_STABILITY_TEST
INVALID_INPUT_TEST
SYNTHETIC_RECOVERY_TEST
GROUP_INDEPENDENCE_TEST
MISSING_DATA_TEST
REPRODUCIBILITY_TEST
PROVENANCE_TEST
ASSUMPTION_FAILURE_TEST
```

## 19.3 Proposed acceptance requirements

| Requirement | Acceptance condition |
|---|---|
| Invalid inputs | Explicit exception or typed failure |
| Numerical singularities | Reported rather than concealed |
| Missing data | Declared mask semantics |
| Empty sample | Explicit handling |
| Randomness | Reproducible seed handling |
| Group splits | No prohibited overlap |
| Calibration | Independent or valid cross-fitted procedure |
| Documentary transfers | Mandatory analogy metadata |
| Evidence promotion | No automatic unsupported promotion |
| Optimized Python | Validation does not depend on runtime assertions |

---

# 20. Integration with ENTER ecosystem

## 20.1 `enter-neuro` → `enter-genomics`

Proposed exports should concentrate on reproducible, consent-compatible statistical summaries rather than unsupported biological mechanisms.

Potential exports:

```json
{
  "representation_family": "BrainToken",
  "analysis_unit": "participant",
  "token_entropy_summary": {},
  "representation_rank_summary": {},
  "phenotype_prediction_summary": {},
  "grouped_uncertainty": {},
  "population_transport_diagnostics": {},
  "identifiability_limitations": [],
  "mechanistic_claim": false
}
```

Possible uses include:

- Representation quality control.
- Statistical association reproducibility.
- Population-shift assessment.
- Confounder sensitivity.
- Comparison of predictive summaries.

Any use of sensitive human neural or genomic data requires appropriate access controls, consent, and privacy review.

## 20.2 `enter-neuro` → `enter-conjectures`

The bridge should distinguish hypotheses from verified observations.

Example:

```json
{
  "conjecture_id": "EN-CONJ-001",
  "statement": "Additional temporal context reduces token-level ambiguity.",
  "scope": {
    "task": "DECLARED_TASK",
    "population": "DECLARED_POPULATION",
    "representation": "DECLARED_CHECKPOINT"
  },
  "evidence_status": "PROPOSED",
  "supporting_algorithms": [
    "EN-ALG-27",
    "EN-ALG-39",
    "EN-ALG-73",
    "EN-ALG-74"
  ],
  "falsification_criteria": [
    "No independent reduction in held-out ambiguity",
    "Effect disappears under participant-level splitting",
    "Improvement depends on prohibited future information"
  ],
  "is_premise": false,
  "BAR_INCREMENT": 0
}
```

## 20.3 Proposed new conjecture registry

| ID | Research hypothesis | Evaluation algorithm |
|---|---|---|
| EN-CONJ-001 | Temporal context reduces task ambiguity | 27, 39, 73 |
| EN-CONJ-002 | Some codebooks are predictively redundant | 56, 75 |
| EN-CONJ-003 | Population aggregation recovers distributed signal | 37 |
| EN-CONJ-004 | Quantization preserves some targets better than others | 74 |
| EN-CONJ-005 | Reconstruction quality and target recovery can diverge | 26, 74 |
| EN-CONJ-006 | Minimal measurement sets vary by task | 25, 73 |
| EN-CONJ-007 | Equivalent clean scores conceal stress differences | 48 |
| EN-CONJ-008 | Session metadata explains part of apparent prediction | 33, 65 |
| EN-CONJ-009 | Cross-scale representation disagreement predicts instability | 54, 76 |
| EN-CONJ-010 | Ambiguity-aware abstention improves selective performance | 78 |
| EN-CONJ-011 | Cross-cohort transfer is asymmetric | 77 |
| EN-CONJ-012 | Additional modalities reduce specific nullspace defects | 26, 40 |
| EN-CONJ-013 | Fine temporal information is more sensitive to pooling | 39, 74 |
| EN-CONJ-014 | Finite observation equivalence conceals mechanism diversity | 29, 63 |
| EN-CONJ-015 | Redundant measurement selection improves failure tolerance | 73 |

All are research hypotheses, not established findings.

---

# 21. Development roadmap

## Phase 1 — Mathematical observability foundation

**Proposed version:** `v0.3.0`

Implement:

```text
EN-ALG-25
EN-ALG-26
EN-ALG-27
EN-ALG-28
EN-ALG-29
EN-ALG-33
EN-ALG-56
EN-ALG-65
EN-ALG-69
EN-ALG-73
```

Deliverables:

- Typed inputs and outputs.
- Registry integration.
- Synthetic benchmarks.
- Numerical validation.
- CLI commands.
- Documentary provenance.

## Phase 2 — Information survival and memory

**Proposed version:** `v0.4.0`

Implement:

```text
EN-ALG-30..32
EN-ALG-34..40
EN-ALG-74
EN-ALG-75
```

Deliverables:

- Temporal memory framework.
- Controlled information bottleneck benchmarks.
- Token survival atlas.
- Exhaustive eight-codebook subset evaluation.

## Phase 3 — Resilience and geometry

**Proposed version:** `v0.5.0`

Implement:

```text
EN-ALG-41..55
EN-ALG-76
```

Deliverables:

- Computational neural-network stress tests.
- Representation geometry diagnostics.
- Cross-scale Pareto frontier.
- Sliding-window consistency checks.

## Phase 4 — Multimodal transport and statistical reliability

**Proposed version:** `v0.6.0`

Implement:

```text
EN-ALG-57..64
EN-ALG-66..68
EN-ALG-70..72
EN-ALG-77
```

Deliverables:

- Multimodal coupling bounds.
- Population transport matrix.
- Nested uncertainty propagation.
- Replication and heterogeneity reports.

## Phase 5 — Integrated evidence system

**Proposed version:** `v0.7.0`

Implement:

```text
EN-ALG-78
EN-ALG-79
EN-ALG-80
```

Deliverables:

- Selective decoder.
- Counterexample engine.
- Evidence compiler.
- ENTER integration artifacts.
- Independent reproduction package.

## 21.1 Computational priorities

| Algorithm | Approximate computational character |
|---|---|
| EN-ALG-25 | Combinatorial optimization |
| EN-ALG-26 | Singular-value decomposition |
| EN-ALG-29 | Hashing or clustering |
| EN-ALG-37 | Repeated model evaluation |
| EN-ALG-40 | Matrix accumulation and eigendecomposition |
| EN-ALG-49 | SVD or randomized low-rank approximation |
| EN-ALG-56 | Token counting |
| EN-ALG-59 | Linear programming |
| EN-ALG-69 | Small constrained linear solve |
| EN-ALG-73 | Weighted greedy set multicoverage |
| EN-ALG-75 | Up to 256 subset evaluations per configuration |
| EN-ALG-79 | Domain-dependent counterexample search |

### Scalability recommendations

For large neural datasets:

- Avoid materializing every sample pair when unnecessary.
- Use blockwise distance computation.
- Use packed binary separation matrices.
- Record approximation errors for approximate neighbor searches.
- Cache development-fold representations.
- Avoid caching artifacts that cross prohibited fold boundaries.
- Use sparse linear algebra where appropriate.
- Separate exact finite certificates from sampled diagnostics.

---

# 22. Research conclusions

## 22.1 Principal finding

The most important mathematical opportunity from the Companion is not simply to transplant additional formulas into neural analysis.

It is to build a systematic framework for determining:

\[
\boxed{
\text{What can be known from a specified observation?}
}
\]

and subsequently:

\[
\boxed{
\text{What additional observation would resolve what remains unknown?}
}
\]

The combination of `Coeff-Supply-A`, `Big-Obs-Fibre-A`, `Fibre-Res-A`, `Psy03-C/D`, `Psy04-A/B`, and `En03-A` provides particularly useful documentary inspiration for that direction.

## 22.2 Strongest original design

**EN-ALG-73 — Neural Fibre Resolution Engine** is the strongest candidate for a flagship addition because it turns observational ambiguity into an actionable measurement-selection problem.

It connects:

- Representation learning.
- Mathematical observability.
- Measurement costs.
- Multimodal complementarity.
- Robustness.
- Finite optimization.
- Scientific uncertainty.

## 22.3 Strongest BrainToken-specific design

**EN-ALG-75 — Counterfactual Codebook Ablation** is particularly attractive because the documented eight-codebook structure permits a complete 256-subset experimental lattice.

Combined with `EN-ALG-74`, it could characterize:

- Which codebooks are necessary for particular tasks.
- Which codebooks are redundant.
- Which combinations contain complementary predictive information.
- How much representation compression is possible before declared task performance deteriorates.
- Whether codebook contributions generalize across cohorts.

## 22.4 Strongest scientific safeguard

**EN-ALG-80 — ENTER Neural Evidence Compiler** should become the central scientific reporting layer.

Its most important function is not producing high scores. It is preventing unsupported conclusions from being promoted when an observation contract, calibration requirement, independence assumption, or identifiability condition fails.

## 22.5 Final recommended architecture

```text
ENTER-NEURO
│
├── OBSERVE
│   ├── Signal contracts
│   ├── Measurement boundaries
│   └── Hierarchical independence
│
├── REPRESENT
│   ├── BrainToken
│   ├── Codebook capacity
│   └── Information survival
│
├── IDENTIFY
│   ├── Observational fibres
│   ├── Nullspace defects
│   └── Hidden-rule ceilings
│
├── RESOLVE
│   ├── Minimal observable supply
│   ├── Robust multicoverage
│   └── Multimodal complementarity
│
├── VALIDATE
│   ├── Stress testing
│   ├── Population transport
│   ├── Calibration
│   └── Counterexamples
│
└── COMPILE
    ├── Scoped evidence
    ├── Unresolved questions
    ├── ENTER-KIS artifacts
    └── Conjecture records
```

---

# 23. Source register

## 23.1 Primary repository

| Source | Role |
|---|---|
| `cheungngo/enter-neuro` | Baseline repository and documented algorithms |
| `README.md` | Current documented architecture |
| `src/enter_neuro/` | Intended implementation target |
| `registries/` | Proposed algorithm registry integration |
| `schemas/` | Proposed evidence schema integration |
| `tests/` | Proposed verification integration |

Repository reference: ([github.com](https://github.com/cheungngo/enter-neuro))

## 23.2 Enter Calculus Companion

| Source | Research relevance |
|---|---|
| Enter Calculus Companion | Manuscript discovery and documentary boundaries |
| Manuscript Browser | Versioned mathematical source inventory |
| Emergence catalogue | Additional cross-disciplinary research navigation |

Primary Companion records: ([enter.grok.me](https://enter.grok.me/))

## 23.3 Mathematical manuscript register

| Author | Manuscript | Relevant structure |
|---|---|---|
| Cheung, N. | Math00-A/B | Recovery metrics and access |
| Cheung, N. | Math01-A/B/C | Spectral and rank constraints |
| Cheung, N. | Math02-A/B/C | Inversion, aggregation, statistical limits |
| Cheung, N. | Math03-C | Truncation |
| Cheung, N. | Math04-A | Rank distinctions |

Source records: ([enter.grok.me](https://enter.grok.me/))

## 23.4 Observability manuscript register

| Author | Manuscript | Relevant structure |
|---|---|---|
| Cheung, N. | Big-Obs-Fibre-A, v2 | Joint observational ambiguity |
| Cheung, N. | Coeff-Supply-A, v2 | Minimal measurement selection |
| Cheung, N. | Fibre-Res-A, v2 | Joint null defects |
| Cheung, N. | I-D-Deadline-A, v2 | Observation deadline inversion |

Source records: ([enter.grok.me](https://enter.grok.me/browse))

## 23.5 Neural computational manuscript register

| Author | Manuscript | Relevant structure |
|---|---|---|
| Cheung, N. | Psy01-A, v1 | Cue margins and pruning |
| Cheung, N. | Psy03-B, v1 | Structural memory |
| Cheung, N. | Psy03-C, v1 | Recurrent perturbation |
| Cheung, N. | Psy03-D, v1 | Hidden-rule observability |
| Cheung, N. | Psy04-A, v1 | Delayed-query benchmark |
| Cheung, N. | Psy04-B, v1 | Complete accessible state |
| Cheung, N. | En03-A, v1 | Observation boundaries |

Source records: ([enter.grok.me](https://enter.grok.me/browse))

## 23.6 Experimental design manuscript register

| Author | Manuscript | Relevant structure |
|---|---|---|
| Cheung, N. | Dual-Ledger-DM-Mind-Obs-A, v2 | Confounding and falsification |
| Cheung, N. | Dual-Ledger-DM-Mind-Obs-B, v2 | Controlled drift cancellation |

The proposed drift algorithm transfers only the experimental-design mathematics, not the manuscripts' speculative physical hypotheses. ([enter.grok.me](https://enter.grok.me/browse))

---

# Appendix A — Final algorithm inventory

```yaml
project: enter-neuro

baseline:
  version: "0.2.0"
  documented_algorithms: 24

proposed_extension:
  first_algorithm: EN-ALG-25
  last_algorithm: EN-ALG-80
  additional_algorithms: 56
  combined_algorithm_count: 80

families:
  observability: 8
  temporal_memory: 8
  neural_resilience: 8
  representation_geometry: 8
  multimodal_inference: 8
  statistical_reliability: 8
  original_integrated_designs: 8

flagship_algorithms:
  - EN-ALG-73
  - EN-ALG-74
  - EN-ALG-75
  - EN-ALG-78
  - EN-ALG-79
  - EN-ALG-80

reference_code:
  - EN-ALG-26
  - EN-ALG-56
  - EN-ALG-69
  - EN-ALG-73

verification:
  full_repository_source_review: false
  exhaustive_manuscript_review: false
  reference_code_executed: false
  synthetic_tests_executed: false
  real_data_evaluation: false
  independent_replication: false
  mathematical_novelty_verified: false

transfer_policy:
  transfer_status: ANALOGY_DECLARED
  is_premise: false
  BAR_INCREMENT: 0
  host_c_created: false
  cortical_register_bar: "0/3"
  time_machine_bar: "0/3"
```

---

# Appendix B — Proposed release description

## `enter-neuro v0.3.0` — Observable Supply and Neural Identifiability

Proposed expansion of the BrainToken neural and behavioral bridge with measurement-selection algorithms, joint nullspace diagnostics, hidden-rule observability, decoder-access accounting, codebook capacity analysis, hierarchical independence verification, polynomial drift cancellation, and the Neural Fibre Resolution Engine.

The extended research roadmap specifies 56 additional algorithms across seven families, targeting a combined registry of 80 algorithms.

All Companion-inspired transfers remain documentary analogies. The extension does not establish a biological mechanism, quantum neural process, clinical outcome, or automatic advancement of any standing ENTER research claim.

---

**End of document**

`ENTER_NEURO_EXTENDED_ALGORITHMIC_SUITE_v0.3.0.md`