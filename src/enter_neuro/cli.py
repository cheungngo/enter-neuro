"""Command-line interface for enter-neuro v0.3.0 (`enter-neuro` / `python -m enter_neuro`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

import numpy as np

from enter_neuro._compat import probe_ecosystem
from enter_neuro._version import BAR_INCREMENT, __kis_version__, __sis_version__, __version__
from enter_neuro.adapter import BraintokenAdapter
from enter_neuro.ast_guard import lint_path
from enter_neuro.extended import (
    COMBINED_80_ALGORITHM_REGISTRY,
    EXTENDED_ALGORITHM_REGISTRY,
    EXTENDED_CONJECTURE_REGISTER_15,
    MANUSCRIPT_SOURCE_REGISTER,
    SCIENTIFIC_POLICY,
    TRANSFER_POLICY,
    EvidenceDimensionStatus,
    ObservationContract,
    ambiguity_aware_selective_decoder,
    codebook_effective_capacity,
    complete_accessible_memory_audit,
    counterexample_guided_neural_audit,
    counterfactual_codebook_ablation,
    delayed_query_benchmark,
    enter_neural_evidence_compiler,
    enter_nfre_x_pipeline,
    hidden_rule_bayes_ceiling,
    joint_nullspace_defect,
    minimal_observable_supply,
    neural_evidence_transport_matrix,
    neural_fibre_resolution_engine,
    polynomial_drift_annihilator,
    representation_tail_budget,
    token_information_survival_atlas,
)
from enter_neuro.gates import audit_reconstruction_fidelity
from enter_neuro.grok_algorithms import (
    EMERGENCE_BRIDGE_CATALOG,
    GROK_ALGORITHM_CATALOG,
    STANDING_LEDGER_LOCKS,
    abba_constant_linear_drift_cancellation,
    cyclic_clock_orbit_ceiling_audit,
    epoch_loss_replacement_pilot,
    finite_history_memory_ceiling,
    four_diagnostic_operational_synthesis,
    thermal_energy_reset_recovery_frontier,
)
from enter_neuro.kis_bridge import verify_sha256_manifest
from enter_neuro.registry import CHECKPOINT_SPECS, MODALITY_ENTRIES
from enter_neuro.summaries import summarize_encoded_window


def _cmd_info() -> int:
    payload = {
        "package": "enter-neuro",
        "version": __version__,
        "sis_version": __sis_version__,
        "kis_version": __kis_version__,
        "bar_increment": BAR_INCREMENT,
        "grok_algorithm_count": len(GROK_ALGORITHM_CATALOG),
        "extended_algorithm_count": len(EXTENDED_ALGORITHM_REGISTRY),
        "total_algorithm_count": len(COMBINED_80_ALGORITHM_REGISTRY),
        "emergence_bridge_count": len(EMERGENCE_BRIDGE_CATALOG),
        "standing_locks": dict(STANDING_LEDGER_LOCKS),
        "transfer_policy": dict(TRANSFER_POLICY),
        "scientific_policy": dict(SCIENTIFIC_POLICY),
        "ecosystem": probe_ecosystem(),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_entries() -> int:
    payload = {
        "checkpoints": {
            k: {
                "repo_id": v.repo_id,
                "encoder_params": v.encoder_params,
                "total_params": v.total_params,
                "shared_across_species": v.shared_across_species,
            }
            for k, v in CHECKPOINT_SPECS.items()
        },
        "entries": {
            k: {
                "checkpoint": v.checkpoint,
                "layout": v.layout,
                "canvas": list(v.canvas),
                "patch": list(v.patch),
                "token_grid": list(v.token_grid),
                "max_tokens": v.max_tokens,
                "unit": v.default_unit,
                "supports_to_physical": v.supports_to_physical,
            }
            for k, v in MODALITY_ENTRIES.items()
        },
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_algorithms(*, include_extended: bool = False) -> int:
    payload: dict[str, object] = {
        "source_companion": "https://enter.grok.me",
        "standing_locks": dict(STANDING_LEDGER_LOCKS),
        "emergence_bridges": list(EMERGENCE_BRIDGE_CATALOG),
        "algorithms": list(GROK_ALGORITHM_CATALOG),
        "extended_available_count": len(EXTENDED_ALGORITHM_REGISTRY),
        "total_suite_count": len(COMBINED_80_ALGORITHM_REGISTRY),
    }
    if include_extended:
        payload["transfer_policy"] = dict(TRANSFER_POLICY)
        payload["scientific_policy"] = dict(SCIENTIFIC_POLICY)
        payload["extended_algorithms"] = list(EXTENDED_ALGORITHM_REGISTRY)
        payload["combined_80_algorithms"] = list(COMBINED_80_ALGORITHM_REGISTRY)
        payload["conjectures_15"] = list(EXTENDED_CONJECTURE_REGISTER_15)
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_manuscript_map() -> int:
    payload = {
        "source_companion": "https://enter.grok.me",
        "manuscript_count": len(MANUSCRIPT_SOURCE_REGISTER),
        "transfer_policy": dict(TRANSFER_POLICY),
        "scientific_policy": dict(SCIENTIFIC_POLICY),
        "manuscripts": list(MANUSCRIPT_SOURCE_REGISTER),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_observability_audit() -> int:
    A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    B_vis = np.array([[1.0, 1.0, 0.0]], dtype=float)
    B_hid = np.array([[0.0, 0.0, 1.0]], dtype=float)
    vis = joint_nullspace_defect(A, B_vis)
    hid = joint_nullspace_defect(A, B_hid)

    O0 = np.array([[0.0], [0.02], [1.0], [1.02]], dtype=float)
    T = np.array([0.0, 2.0, 0.0, 2.0], dtype=float)
    C1 = np.array([[0.0], [0.01], [0.0], [1.5]], dtype=float)
    C2 = np.array([[0.0], [1.5], [0.0], [0.01]], dtype=float)
    supply = minimal_observable_supply(
        O0, T, [C1, C2], np.array([1.0, 1.5]), observable_names=("high_freq_band", "behavioral_pupil")
    )

    Z_disc = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int)
    Y_disc = np.array([0, 1, 0, 1, 0, 0, 1, 1], dtype=int)
    bayes = hidden_rule_bayes_ceiling(Z_disc, Y_disc, observed_decoder_accuracy=0.72)

    out = {
        "visible_target_nullspace": vis.to_envelope(),
        "hidden_target_nullspace": hid.to_envelope(),
        "minimal_observable_supply": supply.to_envelope(),
        "hidden_rule_bayes_ceiling": bayes.to_dict(),
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_fibre_resolution() -> int:
    sep = np.array(
        [[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [0, 1, 0, 1]],
        dtype=int,
    )
    costs = np.array([1.0, 1.0, 2.0, 1.0], dtype=float)
    res = neural_fibre_resolution_engine(sep, costs, budget=3.0)
    print(json.dumps(res.to_envelope(budget=3.0), indent=2))
    return 0


def _cmd_memory_audit() -> int:
    contract = ObservationContract(
        contract_id="OBS-TOKEN-STRICT",
        permitted_inputs=("braintoken_ids", "patch_coordinates"),
        target_outputs=("stimulus_label",),
        memory_policy="RESET_PER_UNIT",
        permitted_controls=("fs_hz",),
        max_lookahead_steps=0,
        allows_subject_identity=False,
        allows_session_metadata=False,
    )
    mem = complete_accessible_memory_audit(
        contract,
        actual_inputs=("braintoken_ids", "patch_coordinates"),
        actual_lookahead_steps=0,
        hidden_state_reset_between_units=True,
        token_only_score=0.81,
        complete_state_score=0.83,
        metadata_only_score=0.51,
    )
    dq = delayed_query_benchmark(n_trials=2000, rng_seed=20261229)
    print(json.dumps({"memory_inventory": mem.to_dict(), "delayed_query_benchmark": dq.to_dict()}, indent=2))
    return 0


def _cmd_capacity_audit() -> int:
    rng = np.random.default_rng(20261229)
    tok_2d = rng.integers(0, 64, size=(256, 8), dtype=np.int64)
    cap = codebook_effective_capacity(tok_2d, codebook_size=4096)
    tail = representation_tail_budget(np.array([0.45, 0.25, 0.15, 0.08, 0.04, 0.02, 0.01]), epsilon=0.05)
    print(json.dumps({"codebook_capacity": cap, "tail_budget": tail.to_dict()}, indent=2))
    return 0


def _cmd_survival_atlas() -> int:
    atlas = token_information_survival_atlas(
        {"coarse_regime": 0.30, "fine_phase": 0.30},
        {
            "raw": {"coarse_regime": 0.06, "fine_phase": 0.05},
            "continuous_64d": {"coarse_regime": 0.07, "fine_phase": 0.08},
            "pq_tokens": {"coarse_regime": 0.08, "fine_phase": 0.16},
            "pooled_summary": {"coarse_regime": 0.10, "fine_phase": 0.26},
        },
        ordered_stages=("raw", "continuous_64d", "pq_tokens", "pooled_summary"),
    )
    print(json.dumps(atlas.to_dict(), indent=2))
    return 0


def _cmd_codebook_ablation() -> int:
    weights = (0.30, 0.24, 0.18, 0.10, 0.06, 0.05, 0.04, 0.03)

    def _val_fn(subset: tuple[int, ...]) -> float:
        base = sum(weights[i] for i in subset)
        synergy = 0.05 if (0 in subset and 1 in subset) else 0.0
        redundancy = -0.02 if (6 in subset and 7 in subset) else 0.0
        return base + synergy + redundancy

    cca = counterfactual_codebook_ablation(_val_fn, n_codebooks=8, sufficiency_tolerance=0.05)
    print(json.dumps(cca.to_dict(), indent=2))
    return 0


def _cmd_drift_audit() -> int:
    t_abba = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
    s_abba = np.array([1.0, -1.0, -1.0, 1.0], dtype=float)
    w_abba = polynomial_drift_annihilator(t_abba, s_abba, degree=1)

    t_irreg = np.array([0.0, 0.7, 2.1, 3.8, 5.0, 7.2], dtype=float)
    s_irreg = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0], dtype=float)
    w_quad = polynomial_drift_annihilator(t_irreg, s_irreg, degree=2)

    out = {
        "algorithm_id": "EN-ALG-69",
        "abba_linear_weights": w_abba.tolist(),
        "irregular_quadratic_weights": w_quad.tolist(),
        "quadratic_annihilation_residual": float(abs(np.dot(w_quad, t_irreg**2))),
        "contrast_preservation": float(np.dot(w_quad, s_irreg)),
        "bar_increment": BAR_INCREMENT,
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_transfer_matrix() -> int:
    T = np.array(
        [[0.88, 0.76, 0.71], [0.81, 0.85, 0.74], [0.72, 0.73, 0.84]],
        dtype=float,
    )
    netm = neural_evidence_transport_matrix(
        T,
        cohort_names=("COHORT_SITE_A", "COHORT_SITE_B", "COHORT_SITE_C"),
        task_identifiers=("RESTING_EEG_REGIME", "RESTING_EEG_REGIME", "RESTING_EEG_REGIME"),
    )
    print(json.dumps(netm.to_dict(), indent=2))
    return 0


def _cmd_selective_risk() -> int:
    rng = np.random.default_rng(20261229)
    u_cal = rng.uniform(0.0, 1.0, size=(60, 3))
    l_cal = 0.6 * u_cal[:, 0] + 0.3 * u_cal[:, 1] + rng.uniform(0.0, 0.05, size=60)
    u_ev = rng.uniform(0.0, 1.0, size=(40, 3))
    l_ev = 0.6 * u_ev[:, 0] + 0.3 * u_ev[:, 1] + rng.uniform(0.0, 0.05, size=40)
    preds = np.array([f"STATE_{i % 2}" for i in range(40)])
    aasd = ambiguity_aware_selective_decoder(u_cal, l_cal, u_ev, l_ev, preds, target_min_coverage=0.75)
    print(json.dumps(aasd.to_dict(), indent=2))
    return 0


def _cmd_counterexample_audit() -> int:
    samples = [np.array([1.0, -2.0, 3.0]), np.array([0.5, 1.5, -1.0])]
    audit_inv = counterexample_guided_neural_audit(
        samples,
        lambda x: x / max(float(np.linalg.norm(x)), 1e-12),
        [("scale_x3", lambda x: 3.0 * x)],
        epsilon=1e-9,
        claim_id="C1_SCALE_INVARIANCE_FINITE_SAMPLE",
        exhaustive_finite_domain=False,
    )
    audit_falsified = counterexample_guided_neural_audit(
        samples,
        lambda x: x,
        [("offset_plus_0_5", lambda x: x + 0.5)],
        epsilon=0.1,
        claim_id="C1_OFFSET_INVARIANCE_FALSIFIED",
    )
    print(
        json.dumps(
            {
                "unfalsified_finite_sample": audit_inv.to_dict(),
                "falsified_claim": audit_falsified.to_dict(),
            },
            indent=2,
        )
    )
    return 0


def _cmd_evidence_compile() -> int:
    pkg = enter_neural_evidence_compiler(
        identifiability=EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        robustness=EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        generalization=EvidenceDimensionStatus.PARTIAL,
        calibration=EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        uncertainty_quality=EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        provenance_completeness=EvidenceDimensionStatus.CERTIFIED_UNDER_ASSUMPTIONS,
        gate_statuses={
            "observation_contract": True,
            "group_independence": True,
            "target_definition": True,
            "calibration_integrity": True,
            "uncertainty_reporting": True,
            "source_provenance": True,
        },
        unresolved_questions=("External multi-site cohort replication pending.",),
    )
    print(json.dumps(pkg.to_dict(), indent=2))
    return 0


def _cmd_extended_demo() -> int:
    out = enter_nfre_x_pipeline()
    print(json.dumps(out, indent=2))
    return 0


def _cmd_grok_workbench() -> int:
    epoch = epoch_loss_replacement_pilot(
        code_dimension_d=4, small_reach_loss_p=0.60, large_reach_loss_p=0.20, empirical_small_reach_error=0.58
    ).value.to_dict()
    hist = finite_history_memory_ceiling(
        n_history_labels=8, accessible_classical_symbols_m=3, claimed_empirical_accuracy=0.36
    ).value.to_dict()
    clock = cyclic_clock_orbit_ceiling_audit(
        np.zeros(32, dtype=np.float64), orbit_dimension_d=8
    ).value.to_dict()
    thermal = thermal_energy_reset_recovery_frontier(
        transmissivity_eta=0.64, thermal_population_q=0.10, proposed_reset_error=0.15
    ).value.to_dict()
    abba = abba_constant_linear_drift_cancellation(
        np.array([[1.0, 2.5, 2.6, 1.3], [1.2, 2.7, 2.8, 1.5], [0.9, 2.4, 2.5, 1.2]])
    ).value.to_dict()
    synth = four_diagnostic_operational_synthesis(
        within_fibre_diameter=0.08,
        stage1_error_eps=0.01,
        stage2_holder_exponent=0.5,
        stage2_lipschitz_const=1.0,
        accessible_memory_m=8,
        required_labels_n=4,
        n_samples_input=256,
        n_samples_consumed=256,
        complement_leakage_fraction=0.07,
    ).value.to_dict()

    out = {
        "standing_locks": dict(STANDING_LEDGER_LOCKS),
        "epoch_pilot": epoch,
        "history_ceiling": hist,
        "cyclic_clock": clock,
        "thermal_frontier": thermal,
        "abba_drift": abba,
        "four_diagnostic_synthesis": synth,
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_demo() -> int:
    adapter = BraintokenAdapter.load("human", allow_reference_fallback=True)
    rng = np.random.default_rng(20261229)
    t_grid = np.linspace(0.0, 2.0, 256, dtype=np.float64)
    ch_freqs = np.linspace(6.0, 22.0, 16, dtype=np.float64)[:, None]
    eeg = 30e-6 * np.sin(2.0 * np.pi * ch_freqs * t_grid[None, :]) + rng.normal(
        0.0, 2e-6, size=(16, 256)
    )
    eeg[0, 10:18] = np.nan

    window = adapter.prepare("human/eeg", eeg, fs=128.0)
    tokens = adapter.encode(window)
    decoded = adapter.decode_to_physical(tokens, window)
    gate = audit_reconstruction_fidelity(window, decoded, min_r2=0.75, min_pearson_r=0.85)
    summary = summarize_encoded_window(tokens, donor_id="DEMO_DONOR_01", adapter=adapter)

    out = {
        "backend_mode": adapter.backend_mode.value,
        "checkpoint_sha256": tokens.checkpoint_sha256,
        "n_tokens": tokens.n_tokens,
        "grid": list(tokens.grid),
        "gate": gate.value.to_dict(),
        "summary": {
            "mean_codebook_entropy": summary.value.mean_codebook_entropy.to_serializable(),
            "temporal_transition_rate": summary.value.temporal_transition_rate.to_serializable(),
            "latent_effective_rank": summary.value.latent_effective_rank.to_serializable(),
        },
        "scientific_digest": summary.scientific_digest(),
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_ast_audit(paths: Sequence[str]) -> int:
    violations = []
    for p in paths:
        violations.extend(lint_path(p))
    payload = {
        "violation_count": len(violations),
        "violations": [v.to_dict() for v in violations],
    }
    print(json.dumps(payload, indent=2))
    return 0 if len(violations) == 0 else 1


def _cmd_verify_manifest(manifest_path: str) -> int:
    res = verify_sha256_manifest(manifest_path)
    print(json.dumps(res, indent=2))
    return 0 if bool(res["verified"]) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enter-neuro",
        description="ENTER-NEURO v0.3.0 CLI: BrainToken bridge & 80-algorithm enter.grok.me suite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="Show version, governance locks, and ecosystem availability.")
    sub.add_parser("entries", help="List all 4 BrainToken checkpoints and 16 modality specs.")

    p_alg = sub.add_parser("algorithms", help="List baseline 24 or full 80 enter.grok.me algorithms.")
    p_alg.add_argument(
        "--extended",
        action="store_true",
        help="Include extended v0.3.0 algorithms (EN-ALG-25..80) and combined 80-algorithm registry.",
    )

    sub.add_parser("manuscript-map", help="Show documentary enter.grok.me manuscript-to-algorithm map.")
    sub.add_parser("observability-audit", help="Run EN-ALG-25, EN-ALG-26, and EN-ALG-28 observability checks.")
    sub.add_parser("fibre-resolution", help="Run EN-ALG-73 Neural Fibre Resolution Engine worked benchmark.")
    sub.add_parser("memory-audit", help="Run EN-ALG-33 accessible memory inventory and EN-ALG-34 delayed-query.")
    sub.add_parser("capacity-audit", help="Run EN-ALG-55 tail budget and EN-ALG-56 8-codebook capacity audit.")
    sub.add_parser("survival-atlas", help="Run EN-ALG-74 Token Information Survival Atlas across 4 stages.")
    sub.add_parser("codebook-ablation", help="Run EN-ALG-75 exact 256-subset Shapley codebook ablation.")
    sub.add_parser("drift-audit", help="Run EN-ALG-69 GLS polynomial drift annihilator (ABBA + irregular quadratic).")
    sub.add_parser("transfer-matrix", help="Run EN-ALG-77 Neural Evidence Transport Matrix cross-cohort audit.")
    sub.add_parser("selective-risk", help="Run EN-ALG-78 Ambiguity-Aware Selective Decoder abstention curve.")
    sub.add_parser("counterexample-audit", help="Run EN-ALG-79 Counterexample-Guided Neural Audit.")
    sub.add_parser("evidence-compile", help="Run EN-ALG-80 ENTER Neural Evidence Compiler with 6 mandatory gates.")
    sub.add_parser("extended-demo", help="Run flagship integrated ENTER-NFRE-X 12-stage workflow.")

    sub.add_parser("grok-workbench", help="Execute a verification sweep across baseline enter.grok.me workbenches.")
    sub.add_parser("demo", help="Run a synthetic mask-aware human/eeg tokenization & fidelity audit.")

    p_ast = sub.add_parser("ast-audit", help="Run static ENTER-NEURO AST guard on Python/notebook paths.")
    p_ast.add_argument("paths", nargs="+", help="Files or directories to audit.")

    p_man = sub.add_parser("verify-manifest", help="Verify an ENTER-SHA256-MANIFEST/2.0 file.")
    p_man.add_argument("manifest", help="Path to SHA256_MANIFEST.json.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "info": _cmd_info,
        "entries": _cmd_entries,
        "manuscript-map": _cmd_manuscript_map,
        "observability-audit": _cmd_observability_audit,
        "fibre-resolution": _cmd_fibre_resolution,
        "memory-audit": _cmd_memory_audit,
        "capacity-audit": _cmd_capacity_audit,
        "survival-atlas": _cmd_survival_atlas,
        "codebook-ablation": _cmd_codebook_ablation,
        "drift-audit": _cmd_drift_audit,
        "transfer-matrix": _cmd_transfer_matrix,
        "selective-risk": _cmd_selective_risk,
        "counterexample-audit": _cmd_counterexample_audit,
        "evidence-compile": _cmd_evidence_compile,
        "extended-demo": _cmd_extended_demo,
        "grok-workbench": _cmd_grok_workbench,
        "demo": _cmd_demo,
    }
    if args.command in dispatch:
        return dispatch[args.command]()
    if args.command == "algorithms":
        return _cmd_algorithms(include_extended=bool(args.extended))
    if args.command == "ast-audit":
        return _cmd_ast_audit(args.paths)
    if args.command == "verify-manifest":
        return _cmd_verify_manifest(args.manifest)
    return 2


if __name__ == "__main__":
    sys.exit(main())
