# Changelog

All notable changes to `enter-neuro` are documented in this file.

## [0.3.0] - 2026-12-29 — Observable Supply, Neural Identifiability & Extended 80-Algorithm Suite

### Added
- **Extended 56-Algorithm Suite (`enter_neuro.extended`, `EN-ALG-25`..`EN-ALG-80`)**:
  Implements the complete *ENTER-NEURO Extended Algorithmic Research & Development Specification*,
  expanding the executable registry from 24 to **80 algorithms** across seven new families:
  1. *Observability & Identifiability (`EN-ALG-25`..`EN-ALG-32`)*: `minimal_observable_supply`,
     `joint_nullspace_defect`, `conditional_fibre_refinement`, `hidden_rule_bayes_ceiling`,
     `observational_equivalence_partition`, `hypercube_affinity_risk_audit`,
     `observation_deadline_inversion`, `nonlinear_identifiability_gap`.
  2. *Temporal Memory & Information Recovery (`EN-ALG-33`..`EN-ALG-40`)*:
     `complete_accessible_memory_audit`, `delayed_query_benchmark`, `query_freshness_audit`,
     `persistent_register_control`, `distributed_population_recovery`, `retained_weight_inversion`,
     `temporal_information_half_life`, `multirate_observability_gramian`.
  3. *Neural Resilience & Structural Repair (`EN-ALG-41`..`EN-ALG-48`)*:
     `cue_margin_certificate`, `pruning_schedule_equivalence`, `recurrent_perturbation_certificate`,
     `structural_memory_index`, `repair_budget_optimizer`, `rule_switch_observability`,
     `probe_attribution_decomposition`, `equal_performance_stress_gap`.
  4. *Representation Geometry & Multiscale Analysis (`EN-ALG-49`..`EN-ALG-56`)*:
     `effective_rank_spectrum`, `spectral_subspace_stability`, `local_global_gluing_audit`,
     `persistent_cycle_stability`, `cross_checkpoint_geometry_transport`,
     `multiscale_geometry_commutator`, `representation_tail_budget`, `codebook_effective_capacity`.
  5. *Causal Structure & Multimodal Inference (`EN-ALG-57`..`EN-ALG-64`)*:
     `scheduled_ancestor_audit`, `observation_boundary_audit`, `multimodal_coupling_bounds` (exact LP),
     `cross_modal_redundancy_synergy`, `temporal_directionality_controls`, `population_overlap_audit`,
     `mechanism_nonuniqueness_audit`, `matched_intervention_contrast`.
  6. *Statistical Reliability & Uncertainty (`EN-ALG-65`..`EN-ALG-72`)*:
     `hierarchical_exchangeability_audit`, `cluster_effective_sample_size`,
     `missingness_sensitivity_envelope`, `groupwise_calibration_shift`,
     `polynomial_drift_annihilator` (irregular-time GLS), `sequential_evidence_portfolio`,
     `nested_uncertainty_propagation`, `replication_consistency_audit`.
  7. *Original Integrated Algorithms (`EN-ALG-73`..`EN-ALG-80`) + Flagship `ENTER-NFRE-X`*:
     `neural_fibre_resolution_engine` (`NFRE`), `token_information_survival_atlas` (`TISA`),
     `counterfactual_codebook_ablation` (`CCA`, exact $2^8=256$ Shapley),
     `cross_scale_observability_frontier` (`CSOF`), `neural_evidence_transport_matrix` (`NETM`),
     `ambiguity_aware_selective_decoder` (`AASD`), `counterexample_guided_neural_audit` (`CGNA`),
     `enter_neural_evidence_compiler` (`ENEC`), and `enter_nfre_x_pipeline`.
- **Machine-Readable JSON Registries, JSON Schemas, Documentation, Examples & 14 New CLI Subcommands**:
  `registries/{extended_algorithms,manuscript_sources,observation_contracts,evidence_statuses}.json`,
  `schemas/{extended_algorithm,observation_contract,fibre_resolution,evidence_artifact}.schema.json`,
  `docs/*.md`, `examples/*.py`, and `tests/extended/test_*.py` (`SYN-01`..`SYN-20`).

## [0.2.0] - 2026-12-29
- Added `EN-ALG-01`..`EN-ALG-24` (`enter_neuro.grok_algorithms`), `sliding_window.py`, and `calibration.py`.

## [0.1.0] - 2026-12-29
- Initial BrainToken adapter, mask-aware $R^2$ gates, Bell-McCaffrey `CR2` OLS, cross-species firewall,
  circular nulls, washout `TOST`, 3D fMRI Moran surrogates, `ENTER-KIS 2.0` export, and AST guard.
