"""Verification tests for enter.grok.me-inspired algorithms EN-ALG-13 through EN-ALG-24."""

from __future__ import annotations

import json

import numpy as np

import enter_neuro as en
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _check_grok_envelope(payload: dict) -> None:
    dumped = json.dumps(payload, allow_nan=False)
    if "NaN" in dumped or "Infinity" in dumped:
        raise AssertionError("Non-RFC8259 float leaked into JSON.")
    if payload["bar_increment"] != 0 or payload["is_premise"] is not False:
        raise AssertionError("Standing premise/BAR_INCREMENT lock violated.")
    if payload["transfer_status"] != "ANALOGY_DECLARED":
        raise AssertionError("transfer_status must be ANALOGY_DECLARED.")


def test_en_alg_13_to_16_emergence_and_tomography() -> None:
    # EN-ALG-13: Euclidean RDM vs non-Euclidean metric violation
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    d_euc = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    r13_ok = en.schoenberg_euclidean_gram_embeddability(d_euc, intrinsic_dim_n=3).value
    _check_grok_envelope(r13_ok.to_dict())
    if not r13_ok.is_euclidean_psd or r13_ok.unknown_frame_null_count != 6:
        raise AssertionError(f"Expected Euclidean PSD & null_count=6, got {r13_ok.to_dict()}")

    # Triangle-inequality-violating hollow matrix -> negative Schoenberg eigenvalue
    d_bad = np.array([[0, 1, 1, 10], [1, 0, 1, 1], [1, 1, 0, 1], [10, 1, 1, 0]], dtype=float)
    r13_bad = en.schoenberg_euclidean_gram_embeddability(d_bad, intrinsic_dim_n=2).value
    if r13_bad.is_euclidean_psd:
        raise AssertionError("Non-Euclidean RDM must fail Schoenberg PSD check.")

    # EN-ALG-14: Multimode Hankel recovers 10 Hz and 22 Hz damped oscillations
    fs = 100.0
    t = np.arange(120, dtype=np.float64) / fs
    sig = np.exp(-1.5 * t) * np.cos(2.0 * np.pi * 10.0 * t) + 0.8 * np.exp(-0.8 * t) * np.cos(
        2.0 * np.pi * 22.0 * t
    )
    r14 = en.multimode_hankel_echo_recovery(sig, fs=fs, n_modes_q=2).value
    _check_grok_envelope(r14.to_dict())
    rec_f = sorted(r14.recovered_frequencies_hz)
    if abs(rec_f[0] - 10.0) > 0.3 or abs(rec_f[1] - 22.0) > 0.3:
        raise AssertionError(f"Hankel failed to recover [10, 22] Hz: {rec_f}")

    # EN-ALG-15: Collinear target & nuisance -> Fisher blindness; orthogonal -> full Fisher preserved
    j_col = np.arange(1, 21, dtype=np.float64).reshape(-1, 1)
    r15_blind = en.projected_fisher_schur_uniqueness(j_col, 2.0 * j_col).value
    _check_grok_envelope(r15_blind.to_dict())
    if not r15_blind.fisher_blind_to_target:
        raise AssertionError("Target collinear with nuisance must trigger Schur Fisher blindness.")

    # EN-ALG-16: Smooth wave has positive dyadic decay exponent (valid gluing) vs alternating +-1
    smooth = np.sin(np.linspace(0.0, 2.0 * np.pi, 128))
    r16 = en.dyadic_multiscale_smoothing_residue(smooth, max_dyadic_levels=4).value
    _check_grok_envelope(r16.to_dict())
    if not r16.projective_limit_gluing_valid or r16.scaling_decay_exponent.unwrap() <= 0.0:
        raise AssertionError(f"Smooth wave must pass projective dyadic gluing: {r16.to_dict()}")


def test_en_alg_17_to_21_dual_ledger_and_cortical_guards() -> None:
    rng = np.random.default_rng(777)
    # EN-ALG-17: Ville e-process rejects persistent positive drift & stays calm on zero-mean noise
    r17_sig = en.ville_anytime_valid_eprocess(rng.normal(0.45, 0.25, size=60), alpha=0.05).value
    r17_null = en.ville_anytime_valid_eprocess(rng.normal(0.0, 0.25, size=60), alpha=0.05).value
    _check_grok_envelope(r17_sig.to_dict())
    if not r17_sig.rejects_null_at_alpha or r17_null.rejects_null_at_alpha:
        raise AssertionError("Ville e-process failed signal/null discrimination.")
    if r17_sig.cortical_register_bar != "0/3":
        raise AssertionError("Cortical register bar must remain locked at 0/3.")

    # EN-ALG-18: ABBA exact cancellation of massive constant + linear drift!
    # True treatment effect delta = +1.75; add huge slope +50*t and offset +100
    true_delta = 1.75
    quartets = []
    for k in range(8):
        c0 = 100.0 + 10.0 * k
        slope = 50.0 + 3.0 * k
        # [A(0), B(1), B(2), A(3)]
        row = [
            c0 + slope * 0.0,
            c0 + slope * 1.0 + true_delta,
            c0 + slope * 2.0 + true_delta,
            c0 + slope * 3.0,
        ]
        quartets.append(row)
    r18 = en.abba_constant_linear_drift_cancellation(np.asarray(quartets)).value
    _check_grok_envelope(r18.to_dict())
    if abs(r18.abba_effect_estimate.unwrap() - true_delta) > 1e-10:
        raise AssertionError(f"ABBA failed exact drift cancellation: {r18.abba_effect_estimate.unwrap()}")
    if abs(r18.naive_unbalanced_bias_delta.unwrap()) < 40.0:
        raise AssertionError("Naive AB bias delta should reflect cancelled +50 slope.")

    # EN-ALG-19: Fannes-Audenaert sharp bound always bounds empirical entropy difference
    p = np.array([0.70, 0.20, 0.07, 0.03])
    q = np.array([0.50, 0.30, 0.12, 0.08])
    r19 = en.fannes_audenaert_petz_continuity_bound(p, q).value
    _check_grok_envelope(r19.to_dict())
    if not r19.continuity_inequality_satisfied:
        raise AssertionError(f"Fannes-Audenaert bound violated: {r19.to_dict()}")

    # EN-ALG-20: Host-B -> Host-A transfer never creates Host C
    hb = rng.standard_normal((32, 6))
    ha = hb[:, :3]
    r20 = en.disformal_host_cone_transfer_audit(hb, ha).value
    _check_grok_envelope(r20.to_dict())
    if r20.host_c_created or not r20.causal_cone_inclusion_valid:
        raise AssertionError(f"Host transfer invariant failed: {r20.to_dict()}")

    # EN-ALG-21: Phased pruning & low-rank repair budget
    W = rng.standard_normal((20, 10))
    c1 = rng.standard_normal(10)
    c2 = rng.standard_normal(10)
    r21 = en.pruned_subnetwork_cue_fragility_audit(W, c1, c2, prune_fraction=0.75).value
    _check_grok_envelope(r21.to_dict())
    if r21.minimal_repair_rank_budget < 0 or r21.minimal_repair_rank_budget > 10:
        raise AssertionError("Repair rank budget out of bounds.")


def test_en_alg_22_to_24_governance_and_workbench_example() -> None:
    # EN-ALG-22: Math08-A-v3 ancestor componentwise minimum & Pareto incomparability
    tiers = {"A": (5, 2, 5), "B": (3, 5, 4), "Child": (5, 5, 5)}
    edges = {"Child": ["A", "B"]}
    r22 = en.three_axis_pareto_dag_tier_propagation(tiers, edges).value
    _check_grok_envelope(r22.to_dict())
    if r22.effective_tiers["Child"] != (3, 2, 4):
        raise AssertionError(f"Expected componentwise min (3, 2, 4), got {r22.effective_tiers['Child']}")
    if set(r22.pareto_frontier_nodes) != {"A", "B"} or r22.incomparable_pair_count < 1:
        raise AssertionError("A and B must form an incomparable 2-node Pareto frontier.")

    # EN-ALG-23: Exact Series-VII conjectures.html worked values!
    # At beta = 2.00, tau_end = t / t*, H t* = (1 + 2/log(tau)) / tau, beta > 1 -> convergent integral
    ages = np.linspace(30.0, 200.0, 25)
    a_vals = 1.5 * (ages / 10.0) * (np.log(ages / 10.0) ** 2.0)
    r23 = en.logarithmic_aging_drift_regime_classifier(ages, a_vals, anchor_t_star=10.0).value
    _check_grok_envelope(r23.to_dict())
    if abs(r23.fitted_exponent_beta.unwrap() - 2.0) > 1e-6:
        raise AssertionError(f"Expected beta=2.0, got {r23.fitted_exponent_beta.unwrap()}")
    if not r23.horizon_integral_converges_if_extrapolated or r23.infinite_time_extrapolation_claimed:
        raise AssertionError("Series-VII beta=2.0 classification or extrapolation lock failed.")

    # EN-ALG-24: Compositional square-root degradation (eps=0.01 -> sqrt(eps)=0.10)
    r24 = en.four_diagnostic_operational_synthesis(
        within_fibre_diameter=0.06,
        stage1_error_eps=0.01,
        stage2_holder_exponent=0.5,
        stage2_lipschitz_const=1.0,
        accessible_memory_m=8,
        required_labels_n=4,
        n_samples_input=100,
        n_samples_consumed=100,
        complement_leakage_fraction=0.05,
    ).value
    _check_grok_envelope(r24.to_dict())
    if not r24.compositional_root_degradation_triggered or abs(r24.d4_composed_error_bound - 0.10) > 1e-12:
        raise AssertionError("Compositional square-root degradation check failed.")
    if not r24.standing_locks_intact:
        raise AssertionError("Standing locks must be intact.")

    # Run full 24-algorithm example script
    sys.path.insert(0, str(REPO_ROOT / "examples"))
    import grok_exhaustive_neuro_workbench as wb

    all_out = wb.run_all_24_algorithms()
    if len(all_out) != 24:
        raise AssertionError(f"Expected 24 outputs from workbench example, got {len(all_out)}.")
