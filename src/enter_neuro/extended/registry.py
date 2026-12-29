"""Machine-readable registry for EN-ALG-25..80, combined 80-algorithm suite, and 15 conjectures."""

from __future__ import annotations

from typing import Any

from enter_neuro._version import BAR_INCREMENT
from enter_neuro.extended.contracts import (
    EvidenceLevel,
    ProvenanceClass,
    SCIENTIFIC_POLICY,
    TRANSFER_POLICY,
)
from enter_neuro.grok_algorithms._catalog import GROK_ALGORITHM_CATALOG

_EXTENDED_SPECS: tuple[tuple[str, str, str, str, str, tuple[str, ...], str], ...] = (
    # Family A: Observability and identifiability (25..32)
    ("EN-ALG-25", "minimal_observable_supply", "observability", "observability", "DOCUMENTARY_TRANSFER", ("Coeff-Supply-A",), "P0"),
    ("EN-ALG-26", "joint_nullspace_defect", "observability", "observability", "DOCUMENTARY_TRANSFER", ("Fibre-Res-A",), "P0"),
    ("EN-ALG-27", "conditional_fibre_refinement", "observability", "observability", "DOCUMENTARY_TRANSFER", ("Big-Obs-Fibre-A",), "P1"),
    ("EN-ALG-28", "hidden_rule_bayes_ceiling", "observability", "observability", "DOCUMENTARY_TRANSFER", ("Psy03-D",), "P0"),
    ("EN-ALG-29", "observational_equivalence_partition", "observability", "observability", "DOCUMENTARY_TRANSFER", ("En03-A",), "P1"),
    ("EN-ALG-30", "hypercube_affinity_risk_audit", "observability", "observability", "DOCUMENTARY_TRANSFER", ("Math02-C",), "P1"),
    ("EN-ALG-31", "observation_deadline_inversion", "observability", "observability", "DOCUMENTARY_TRANSFER", ("I-D-Deadline-A",), "P1"),
    ("EN-ALG-32", "nonlinear_identifiability_gap", "observability", "observability", "COMPOSITE_TRANSFER", ("Em13-A", "Fibre-Res-A"), "P1"),
    # Family B: Temporal memory and information recovery (33..40)
    ("EN-ALG-33", "complete_accessible_memory_audit", "temporal_memory", "memory", "DOCUMENTARY_TRANSFER", ("Psy04-B",), "P0"),
    ("EN-ALG-34", "delayed_query_benchmark", "temporal_memory", "memory", "DOCUMENTARY_TRANSFER", ("Psy04-A",), "P1"),
    ("EN-ALG-35", "query_freshness_audit", "temporal_memory", "memory", "DOCUMENTARY_TRANSFER", ("Psy04-B",), "P1"),
    ("EN-ALG-36", "persistent_register_control", "temporal_memory", "memory", "COMPOSITE_TRANSFER", ("Psy03-C", "En03-A"), "P1"),
    ("EN-ALG-37", "distributed_population_recovery", "temporal_memory", "memory", "DOCUMENTARY_TRANSFER", ("Math02-B",), "P1"),
    ("EN-ALG-38", "retained_weight_inversion", "temporal_memory", "memory", "DOCUMENTARY_TRANSFER", ("Math02-A",), "P2"),
    ("EN-ALG-39", "temporal_information_half_life", "temporal_memory", "memory", "COMPOSITE_TRANSFER", ("Psy04-A", "Em10-A"), "P1"),
    ("EN-ALG-40", "multirate_observability_gramian", "temporal_memory", "memory", "COMPOSITE_TRANSFER", ("Em10-A",), "P1"),
    # Family C: Neural resilience and structural repair (41..48)
    ("EN-ALG-41", "cue_margin_certificate", "neural_resilience", "resilience", "DOCUMENTARY_TRANSFER", ("Psy01-A",), "P1"),
    ("EN-ALG-42", "pruning_schedule_equivalence", "neural_resilience", "resilience", "DOCUMENTARY_TRANSFER", ("Psy01-A",), "P1"),
    ("EN-ALG-43", "recurrent_perturbation_certificate", "neural_resilience", "recurrent", "DOCUMENTARY_TRANSFER", ("Psy03-C",), "P0"),
    ("EN-ALG-44", "structural_memory_index", "neural_resilience", "resilience", "DOCUMENTARY_TRANSFER", ("Psy03-B",), "P1"),
    ("EN-ALG-45", "repair_budget_optimizer", "neural_resilience", "resilience", "COMPOSITE_TRANSFER", ("Psy03-A", "Psy03-B"), "P1"),
    ("EN-ALG-46", "rule_switch_observability", "neural_resilience", "recurrent", "DOCUMENTARY_TRANSFER", ("Psy03-D",), "P1"),
    ("EN-ALG-47", "probe_attribution_decomposition", "neural_resilience", "resilience", "DOCUMENTARY_TRANSFER", ("Psy03-C",), "P1"),
    ("EN-ALG-48", "equal_performance_stress_gap", "neural_resilience", "resilience", "DOCUMENTARY_TRANSFER", ("Psy01-A",), "P1"),
    # Family D: Representation geometry and multiscale analysis (49..56)
    ("EN-ALG-49", "effective_rank_spectrum", "representation_geometry", "geometry", "DOCUMENTARY_TRANSFER", ("Math04-A",), "P1"),
    ("EN-ALG-50", "spectral_subspace_stability", "representation_geometry", "geometry", "DOCUMENTARY_TRANSFER", ("Math01-A",), "P1"),
    ("EN-ALG-51", "local_global_gluing_audit", "representation_geometry", "geometry", "COMPOSITE_TRANSFER", ("Em09-C", "Fibre-Res-A"), "P1"),
    ("EN-ALG-52", "persistent_cycle_stability", "representation_geometry", "geometry", "DOCUMENTARY_TRANSFER", ("Chrono-NoClock-A",), "P2"),
    ("EN-ALG-53", "cross_checkpoint_geometry_transport", "representation_geometry", "geometry", "DOCUMENTARY_TRANSFER", ("Math06-B",), "P1"),
    ("EN-ALG-54", "multiscale_geometry_commutator", "representation_geometry", "geometry", "DOCUMENTARY_TRANSFER", ("Dual-Ledger-Smoothing-Residue-A",), "P1"),
    ("EN-ALG-55", "representation_tail_budget", "representation_geometry", "capacity", "DOCUMENTARY_TRANSFER", ("Math03-C",), "P1"),
    ("EN-ALG-56", "codebook_effective_capacity", "representation_geometry", "capacity", "COMPOSITE_TRANSFER", ("Math01-A", "Math01-B", "Math04-A"), "P0"),
    # Family E: Causal structure and multimodal inference (57..64)
    ("EN-ALG-57", "scheduled_ancestor_audit", "multimodal_inference", "multimodal", "DOCUMENTARY_TRANSFER", ("Psy04-B",), "P0"),
    ("EN-ALG-58", "observation_boundary_audit", "multimodal_inference", "multimodal", "DOCUMENTARY_TRANSFER", ("En03-A",), "P1"),
    ("EN-ALG-59", "multimodal_coupling_bounds", "multimodal_inference", "multimodal", "DOCUMENTARY_TRANSFER", ("Big-Obs-Fibre-A",), "P1"),
    ("EN-ALG-60", "cross_modal_redundancy_synergy", "multimodal_inference", "multimodal", "COMPOSITE_TRANSFER", ("Big-Obs-Fibre-A", "Em07-A"), "P1"),
    ("EN-ALG-61", "temporal_directionality_controls", "multimodal_inference", "multimodal", "STANDARD_EXTENSION", (), "P1"),
    ("EN-ALG-62", "population_overlap_audit", "multimodal_inference", "multimodal", "DOCUMENTARY_TRANSFER", ("Dual-Ledger-Host-Transfer-A",), "P1"),
    ("EN-ALG-63", "mechanism_nonuniqueness_audit", "multimodal_inference", "multimodal", "DOCUMENTARY_TRANSFER", ("En03-A",), "P1"),
    ("EN-ALG-64", "matched_intervention_contrast", "multimodal_inference", "multimodal", "DOCUMENTARY_TRANSFER", ("Psy03-D",), "P1"),
    # Family F: Statistical reliability and uncertainty (65..72)
    ("EN-ALG-65", "hierarchical_exchangeability_audit", "statistical_reliability", "uncertainty", "COMPOSITE_TRANSFER", ("Psy03-C",), "P0"),
    ("EN-ALG-66", "cluster_effective_sample_size", "statistical_reliability", "uncertainty", "STANDARD_EXTENSION", (), "P1"),
    ("EN-ALG-67", "missingness_sensitivity_envelope", "statistical_reliability", "uncertainty", "COMPOSITE_TRANSFER", ("Big-Obs-Fibre-A",), "P1"),
    ("EN-ALG-68", "groupwise_calibration_shift", "statistical_reliability", "uncertainty", "STANDARD_EXTENSION", (), "P1"),
    ("EN-ALG-69", "polynomial_drift_annihilator", "statistical_reliability", "drift", "DOCUMENTARY_TRANSFER", ("Dual-Ledger-DM-Mind-Obs-A", "Dual-Ledger-DM-Mind-Obs-B"), "P0"),
    ("EN-ALG-70", "sequential_evidence_portfolio", "statistical_reliability", "uncertainty", "DOCUMENTARY_TRANSFER", ("Math07-A",), "P1"),
    ("EN-ALG-71", "nested_uncertainty_propagation", "statistical_reliability", "uncertainty", "COMPOSITE_TRANSFER", ("Psy03-C", "Math08-A-v3"), "P1"),
    ("EN-ALG-72", "replication_consistency_audit", "statistical_reliability", "uncertainty", "DOCUMENTARY_TRANSFER", ("Math08-A-v3",), "P1"),
    # Family G: Original integrated designs (73..80)
    ("EN-ALG-73", "neural_fibre_resolution_engine", "original_integrated_designs", "fibre_resolution", "ORIGINAL_PROPOSAL", ("Coeff-Supply-A", "Big-Obs-Fibre-A", "Fibre-Res-A"), "P0"),
    ("EN-ALG-74", "token_information_survival_atlas", "original_integrated_designs", "survival_atlas", "ORIGINAL_PROPOSAL", ("EntPhil-v2", "Em07-A"), "P0"),
    ("EN-ALG-75", "counterfactual_codebook_ablation", "original_integrated_designs", "capacity", "ORIGINAL_PROPOSAL", ("Math01-A", "Red06-K"), "P1"),
    ("EN-ALG-76", "cross_scale_observability_frontier", "original_integrated_designs", "survival_atlas", "ORIGINAL_PROPOSAL", ("Math08-A-v3", "Em09-A"), "P1"),
    ("EN-ALG-77", "neural_evidence_transport_matrix", "original_integrated_designs", "multimodal", "ORIGINAL_PROPOSAL", ("Dual-Ledger-Host-Transfer-A",), "P1"),
    ("EN-ALG-78", "ambiguity_aware_selective_decoder", "original_integrated_designs", "selective_decoder", "ORIGINAL_PROPOSAL", ("Em07-B", "Big-Obs-Fibre-A"), "P0"),
    ("EN-ALG-79", "counterexample_guided_neural_audit", "original_integrated_designs", "counterexamples", "ORIGINAL_PROPOSAL", ("X-Enter", "En03-A"), "P0"),
    ("EN-ALG-80", "enter_neural_evidence_compiler", "original_integrated_designs", "evidence", "ORIGINAL_PROPOSAL", ("Math08-A-v3", "Em07-Em13-Unified-Synthesis"), "P0"),
)

EXTENDED_ALGORITHM_REGISTRY: tuple[dict[str, Any], ...] = tuple(
    {
        "algorithm_id": alg_id,
        "function": fn_name,
        "family": fam,
        "module": f"enter_neuro.extended.{mod}",
        "priority": prio,
        "status": "IMPLEMENTED_AND_SYNTHETICALLY_VERIFIED",
        "evidence_level": EvidenceLevel.LEVEL_3_SYNTHETIC_PROPERTY_VERIFICATION.value,
        "provenance_class": ProvenanceClass(p_cls).value,
        "documentary_sources": [
            {"author": "Ngo Cheung", "manuscript": ms, "role": "DOCUMENTARY_ANALOGY"} for ms in srcs
        ],
        **dict(TRANSFER_POLICY),
        "bar_increment": BAR_INCREMENT,
        **dict(SCIENTIFIC_POLICY),
    }
    for alg_id, fn_name, fam, mod, p_cls, srcs, prio in _EXTENDED_SPECS
)

COMBINED_80_ALGORITHM_REGISTRY: tuple[dict[str, Any], ...] = tuple(
    [
        {
            "algorithm_id": item["id"],
            "function": item["name"],
            "family": "baseline_mathematical_suite",
            "module": f"enter_neuro.grok_algorithms.{item['module']}",
            "priority": "BASELINE",
            "status": "IMPLEMENTED_AND_SYNTHETICALLY_VERIFIED",
            "evidence_level": EvidenceLevel.LEVEL_3_SYNTHETIC_PROPERTY_VERIFICATION.value,
            "provenance_class": ProvenanceClass.DOCUMENTARY_TRANSFER.value,
            "documentary_sources": [
                {"author": "Ngo Cheung", "manuscript": ms, "role": "DOCUMENTARY_ANALOGY"}
                for ms in item["source_manuscripts"]
            ],
            **dict(TRANSFER_POLICY),
            "bar_increment": BAR_INCREMENT,
            **dict(SCIENTIFIC_POLICY),
        }
        for item in GROK_ALGORITHM_CATALOG
    ]
    + list(EXTENDED_ALGORITHM_REGISTRY)
)

MANUSCRIPT_SOURCE_REGISTER: tuple[dict[str, Any], ...] = (
    {"manuscript": "Math00-A", "author": "Ngo Cheung", "structure": "Recovery conventions & metric separation", "algorithms": ["EN-ALG-01"]},
    {"manuscript": "Math00-B", "author": "Ngo Cheung", "structure": "Seven access contracts & decoder inventory", "algorithms": ["EN-ALG-01", "EN-ALG-33"]},
    {"manuscript": "Math01-A", "author": "Ngo Cheung", "structure": "Spectral stability & subspace perturbation", "algorithms": ["EN-ALG-09", "EN-ALG-50", "EN-ALG-56", "EN-ALG-75"]},
    {"manuscript": "Math02-A", "author": "Ngo Cheung", "structure": "Generating polynomial & retained-weight inversion", "algorithms": ["EN-ALG-38"]},
    {"manuscript": "Math02-B", "author": "Ngo Cheung", "structure": "Population vs individual channel recovery", "algorithms": ["EN-ALG-37"]},
    {"manuscript": "Math02-C", "author": "Ngo Cheung", "structure": "Hypercube statistical affinity lower bounds", "algorithms": ["EN-ALG-30"]},
    {"manuscript": "Math03-C", "author": "Ngo Cheung", "structure": "Truncation tail budgets", "algorithms": ["EN-ALG-12", "EN-ALG-55"]},
    {"manuscript": "Math04-A", "author": "Ngo Cheung", "structure": "Distinct notions of algebraic/spectral rank", "algorithms": ["EN-ALG-49", "EN-ALG-56"]},
    {"manuscript": "Math06-B", "author": "Ngo Cheung", "structure": "Schoenberg Gram embeddability & geometry transport", "algorithms": ["EN-ALG-13", "EN-ALG-53"]},
    {"manuscript": "Math07-A", "author": "Ngo Cheung", "structure": "Predictable-variance Freedman & sequential portfolios", "algorithms": ["EN-ALG-17", "EN-ALG-70"]},
    {"manuscript": "Math08-A-v3", "author": "Ngo Cheung", "structure": "Multi-axis partial-order tier propagation", "algorithms": ["EN-ALG-22", "EN-ALG-72", "EN-ALG-80"]},
    {"manuscript": "Coeff-Supply-A", "author": "Ngo Cheung", "structure": "Hitting-set separation & minimal observable supply", "algorithms": ["EN-ALG-25", "EN-ALG-73"]},
    {"manuscript": "Big-Obs-Fibre-A", "author": "Ngo Cheung", "structure": "Conditional observational ambiguity & joint fibres", "algorithms": ["EN-ALG-02", "EN-ALG-03", "EN-ALG-27", "EN-ALG-59", "EN-ALG-73"]},
    {"manuscript": "Fibre-Res-A", "author": "Ngo Cheung", "structure": "Joint nullspace defects & invisible target directions", "algorithms": ["EN-ALG-26", "EN-ALG-32", "EN-ALG-51", "EN-ALG-73"]},
    {"manuscript": "I-D-Deadline-A", "author": "Ngo Cheung", "structure": "Minimum certified observation duration inversion", "algorithms": ["EN-ALG-31"]},
    {"manuscript": "Psy01-A", "author": "Ngo Cheung", "structure": "Cue margins, pruning schedule equivalence & stress gaps", "algorithms": ["EN-ALG-21", "EN-ALG-41", "EN-ALG-42", "EN-ALG-48"]},
    {"manuscript": "Psy03-B", "author": "Ngo Cheung", "structure": "Damage persistence & structural repair optimization", "algorithms": ["EN-ALG-44", "EN-ALG-45"]},
    {"manuscript": "Psy03-C", "author": "Ngo Cheung", "structure": "Recurrent perturbation certificates & probe attribution", "algorithms": ["EN-ALG-36", "EN-ALG-43", "EN-ALG-47", "EN-ALG-65"]},
    {"manuscript": "Psy03-D", "author": "Ngo Cheung", "structure": "Hidden-rule Bayes ceilings & matched interventions", "algorithms": ["EN-ALG-28", "EN-ALG-46", "EN-ALG-64"]},
    {"manuscript": "Psy04-A", "author": "Ngo Cheung", "structure": "Two-bit delayed-query bottleneck benchmark", "algorithms": ["EN-ALG-34", "EN-ALG-39"]},
    {"manuscript": "Psy04-B", "author": "Ngo Cheung", "structure": "Complete accessible decoder state & scheduled ancestors", "algorithms": ["EN-ALG-33", "EN-ALG-35", "EN-ALG-57"]},
    {"manuscript": "En03-A", "author": "Ngo Cheung", "structure": "Observation boundaries, equivalence partitions & nonuniqueness", "algorithms": ["EN-ALG-29", "EN-ALG-36", "EN-ALG-58", "EN-ALG-63"]},
    {"manuscript": "Dual-Ledger-DM-Mind-Obs-A/B", "author": "Ngo Cheung", "structure": "ABBA & polynomial drift cancellation experimental design", "algorithms": ["EN-ALG-18", "EN-ALG-69"]},
)

EXTENDED_CONJECTURE_REGISTER_15: tuple[dict[str, Any], ...] = (
    {"conjecture_id": "EN-CONJ-001", "statement": "Temporal context reduces task ambiguity", "algorithms": ["EN-ALG-27", "EN-ALG-39", "EN-ALG-73"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-002", "statement": "Some codebooks are predictively redundant", "algorithms": ["EN-ALG-56", "EN-ALG-75"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-003", "statement": "Population aggregation recovers distributed signal", "algorithms": ["EN-ALG-37"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-004", "statement": "Quantization preserves some targets better than others", "algorithms": ["EN-ALG-74"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-005", "statement": "Reconstruction quality and target recovery can diverge", "algorithms": ["EN-ALG-26", "EN-ALG-74"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-006", "statement": "Minimal measurement sets vary by task", "algorithms": ["EN-ALG-25", "EN-ALG-73"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-007", "statement": "Equivalent clean scores conceal stress differences", "algorithms": ["EN-ALG-48"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-008", "statement": "Session metadata explains part of apparent prediction", "algorithms": ["EN-ALG-33", "EN-ALG-65"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-009", "statement": "Cross-scale representation disagreement predicts instability", "algorithms": ["EN-ALG-54", "EN-ALG-76"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-010", "statement": "Ambiguity-aware abstention improves selective performance", "algorithms": ["EN-ALG-78"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-011", "statement": "Cross-cohort transfer is asymmetric", "algorithms": ["EN-ALG-77"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-012", "statement": "Additional modalities reduce specific nullspace defects", "algorithms": ["EN-ALG-26", "EN-ALG-40"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-013", "statement": "Fine temporal information is more sensitive to pooling", "algorithms": ["EN-ALG-39", "EN-ALG-74"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-014", "statement": "Finite observation equivalence conceals mechanism diversity", "algorithms": ["EN-ALG-29", "EN-ALG-63"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
    {"conjecture_id": "EN-CONJ-015", "statement": "Redundant measurement selection improves failure tolerance", "algorithms": ["EN-ALG-73"], "is_premise": False, "BAR_INCREMENT": BAR_INCREMENT},
)
