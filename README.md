# enter-neuro (`v0.3.0`)

**Observable Supply, Neural Identifiability, BrainToken Bridge & 80-Algorithm Suite for `enter-genomics` and `enter-conjectures` (`ENTER-SIS 4.4` + `ENTER-KIS 2.0`)**

`enter-neuro` connects BAAI's Apache-2.0 [**BrainToken**](https://github.com/BAAI-Brain-Inspired-Group/braintoken) (`baai-brain/braintoken-1221-*`, 4 checkpoints, 16 modalities, `8 x 4,096` PQ codebooks) and **BrainRosetta** open cohorts to `cheungngo/enter-genomics` and `cheungngo/enter-conjectures`.

In **`v0.3.0`**, `enter-neuro` expands from 24 to **80 executable algorithms** (`EN-ALG-01`..`EN-ALG-80` plus the flagship **`ENTER-NFRE-X`** integrated pipeline), shifting neural foundation-model evaluation from *"tokenize -> predict -> report accuracy"* to *"declare accessible contract -> tokenize -> quantify survival & nullspace defects -> select minimal resolving observables -> stress/transfer test -> abstain under ambiguity -> compile gate-checked evidence"*.

Every mathematical transfer from [**enter.grok.me**](https://enter.grok.me) (*Enter Calculus Companion*) enforces `TRANSFER_POLICY` and `SCIENTIFIC_POLICY` (`transfer_status = "ANALOGY_DECLARED"`, `is_premise = False`, `BAR_INCREMENT = 0`, `host_c_created = False`, `cortical_register_bar = "0/3"`, `time_machine_bar = "0/3"`, `biological_mechanism_identified = False`, `causal_identification_established = False`).

## Complete 80-Algorithm Architecture

| Family | Range | Count | Subpackage / Module | Flagship Capabilities |
| :--- | :--- | ---: | :--- | :--- |
| Baseline Companion Suite | `EN-ALG-01`..`24` | 24 | `enter_neuro.grok_algorithms` | Readout/fibres, clocks/holonomy, thermal channels, Hankel/Fisher, Ville/ABBA |
| A. Observability & Identifiability | `EN-ALG-25`..`32` | 8 | `enter_neuro.extended.observability` | `minimal_observable_supply` (`Coeff-Supply-A`), `joint_nullspace_defect` (`Fibre-Res-A`), `hidden_rule_bayes_ceiling` (`Psy03-D`) |
| B. Temporal Memory & Access | `EN-ALG-33`..`40` | 8 | `enter_neuro.extended.memory` | `complete_accessible_memory_audit` (`Psy04-B`), `delayed_query_benchmark` (`Psy04-A`), `multirate_observability_gramian` |
| C. Resilience & Structural Repair | `EN-ALG-41`..`48` | 8 | `enter_neuro.extended.{recurrent,resilience}` | `recurrent_perturbation_certificate` (`Psy03-C`), `cue_margin_certificate` (`Psy01-A`), `repair_budget_optimizer` (`Psy03-A/B`) |
| D. Representation Geometry & Capacity | `EN-ALG-49`..`56` | 8 | `enter_neuro.extended.{geometry,capacity}` | `effective_rank_spectrum` (`Math04-A`), `local_global_gluing_audit`, `codebook_effective_capacity` |
| E. Causal Controls & Multimodal | `EN-ALG-57`..`64` | 8 | `enter_neuro.extended.multimodal` | `scheduled_ancestor_audit` (`Psy04-B`), `multimodal_coupling_bounds` (exact LP), `mechanism_nonuniqueness_audit` (`En03-A`) |
| F. Statistical Reliability & Drift | `EN-ALG-65`..`72` | 8 | `enter_neuro.extended.{drift,uncertainty}` | `hierarchical_exchangeability_audit`, `polynomial_drift_annihilator` (irregular GLS), `sequential_evidence_portfolio` |
| G. Original Integrated Designs | `EN-ALG-73`..`80` | 8 | `enter_neuro.extended.{fibre_resolution,survival_atlas,capacity,multimodal,selective_decoder,counterexamples,evidence}` | `NFRE` (`73`), `TISA` (`74`), `CCA` 256-subset Shapley (`75`), `CSOF` (`76`), `NETM` (`77`), `AASD` (`78`), `CGNA` (`79`), `ENEC` (`80`) + `ENTER-NFRE-X` |

## CLI Reference (`v0.3.0`)

```bash
# Core & Baseline commands
enter-neuro info
enter-neuro entries
enter-neuro algorithms
enter-neuro algorithms --extended
enter-neuro grok-workbench
enter-neuro demo

# Extended v0.3.0 observability, capacity, survival, counterfactual & compiler commands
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

# Static AST & SHA-256 verification
enter-neuro ast-audit src tests examples
enter-neuro verify-manifest manifests/SHA256_MANIFEST.json
python -m pytest && python -O -m pytest
```
