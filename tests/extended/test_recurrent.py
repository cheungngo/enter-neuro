"""Tests for EN-ALG-41..48 Resilience & Recurrent Stability and SYN-09..SYN-11 benchmarks."""

from __future__ import annotations

import numpy as np
import enter_neuro as en


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_cue_margin_and_syn09_pruning_schedule_equivalence() -> None:
    logits = np.array([[3.0, 1.0, 0.0], [2.5, 0.5, -1.0], [0.2, 1.8, 0.0]], dtype=float)
    labels = np.array([0, 0, 1], dtype=int)
    cm = en.cue_margin_certificate(logits, labels, lipschitz_constant=2.0)
    _expect(abs(cm.clean_accuracy - 1.0) < 1e-12 and cm.median_certified_radius > 0.35, f"Unexpected margin cert: {cm}")

    # SYN-09: Fixed-weight phased pruning [12, 8, 5] equals one-shot pruning [5]
    weights = np.array([-0.9, 0.1, 0.85, -0.4, 0.72, -0.05, 0.63, -0.51, 0.33, -0.28, 0.95, -0.15, 0.44, -0.60])
    pr = en.pruning_schedule_equivalence(weights, phased_retention_counts=[12, 8, 5])
    _expect(pr.masks_identical and pr.hamming_mask_disagreement == 0, "Fixed-weight phased and one-shot masks must match identically")


def test_syn10_recurrent_perturbation_certificate_regimes_and_rule_switch() -> None:
    # SYN-10: Contractive L_h < 1, marginal L_h == 1, expansive L_h > 1
    c_con = en.recurrent_perturbation_certificate(
        lipschitz_h=0.5, lipschitz_x=1.0, horizon_t=10, input_eps=0.1, initial_state_delta0=0.0, empirical_max_deviation=0.18
    )
    _expect(c_con.stability_regime == "CONTRACTIVE_UNIFORMLY_BOUNDED" and c_con.certified_upper_bound < 0.20, "Contractive bound < 0.2")
    _expect(c_con.bound_holds_empirically, "Empirical deviation 0.18 <= certified bound")

    c_unit = en.recurrent_perturbation_certificate(
        lipschitz_h=1.0, lipschitz_x=0.5, horizon_t=8, input_eps=0.1, initial_state_delta0=0.2
    )
    _expect(abs(c_unit.certified_upper_bound - (0.2 + 8 * 0.5 * 0.1)) < 1e-12, "Unit Lipschitz bound must be linear")

    c_exp = en.recurrent_perturbation_certificate(
        lipschitz_h=1.5, lipschitz_x=1.0, horizon_t=6, input_eps=0.1
    )
    _expect(c_exp.stability_regime == "EXPANSIVE_EXPONENTIAL_SENSITIVITY" and c_exp.certified_upper_bound > 2.0, "Expansive growth expected")

    # EN-ALG-46: 3 rules where 2 rules produce identical outputs across all 2 inputs -> A_R* = (2 + 2) / (3 * 2) = 2/3
    tbl = np.array([[0, 1], [0, 1], [1, 0]], dtype=int)
    rso = en.rule_switch_observability(
        tbl, no_cue_accuracy=0.60, historical_context_accuracy=0.75, explicit_cue_accuracy=0.95, oracle_rule_accuracy=0.99
    )
    _expect(rso.functionally_duplicate_rule_pairs == 1 and abs(rso.bayes_rule_identification_ceiling - (2.0 / 3.0)) < 1e-12, f"Unexpected RSO: {rso}")


def test_structural_memory_repair_optimizer_probe_did_and_syn11_stress_gap() -> None:
    masks = np.array(
        [
            [1, 1, 1, 1],
            [1, 0, 0, 1],
            [1, 1, 0, 1],
        ],
        dtype=bool,
    )
    smi = en.structural_memory_index(masks, window_a=1, window_b=2)
    _expect(abs(smi.persistent_removal_fraction - 0.25) < 1e-12 and abs(smi.transiently_restored_fraction - 0.25) < 1e-12, f"Unexpected SMI: {smi}")

    # EN-ALG-45: Repair budget optimizer on held-out split
    rng = np.random.default_rng(20261229)
    w_true = np.array([2.5, 0.05, -2.2, 0.02, 1.8], dtype=float)
    damaged = np.array([False, True, False, True, False], dtype=bool)
    X_dev = rng.normal(size=(80, 5))
    y_dev = X_dev @ w_true
    X_eval = rng.normal(size=(80, 5))
    y_eval = X_eval @ w_true
    rep = en.repair_budget_optimizer(
        w_true, damaged, np.ones(5), budget=2.0, X_dev=X_dev, y_dev=y_dev, X_eval=X_eval, y_eval=y_eval
    )
    _expect(rep.heldout_loss_gradient < rep.heldout_loss_damaged * 0.35, f"Expected major loss drop after budgeted repair: {rep}")
    _expect(set(rep.restored_indices_magnitude) == {0, 2}, "Expected top-2 magnitude indices {0, 2} restored")

    # EN-ALG-47: Probe attribution DiD
    did = en.probe_attribution_decomposition(a_m0_p0=0.52, a_m0_p1=0.62, a_m1_p0=0.58, a_m1_p1=0.88)
    _expect(abs(did.did_interaction_d - 0.20) < 1e-12 and not did.causal_attribution_certified, "Expected DiD 0.20")

    # SYN-11: Equal clean score (0.92 vs 0.92) diverging sharply under noise stress
    s_grid = np.array([0.0, 0.5, 1.0], dtype=float)
    m1 = np.array([0.92, 0.89, 0.84], dtype=float)
    m2 = np.array([0.92, 0.65, 0.44], dtype=float)
    gap = en.equal_performance_stress_gap(s_grid, m1, m2)
    _expect(gap.clean_equivalence_satisfied and gap.more_robust_model == "model_1" and gap.integrated_stress_gap > 0.20, f"Unexpected stress gap: {gap}")
