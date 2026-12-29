"""Tests for EN-ALG-25..32 Observability family and SYN-01..SYN-04 benchmarks."""

from __future__ import annotations

import numpy as np
import pytest
import enter_neuro as en


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_syn01_minimal_observable_supply_exact_vs_greedy() -> None:
    # SYN-01: Two candidate observables cost 1.0 each cover all 2 collisions (cost 2.0),
    # while one decoy observable covers both at cost 2.8, and another decoy covers 1 at cost 0.9.
    base_obs = np.array([[0.0], [0.01], [5.0], [5.01]], dtype=float)
    targets = np.array([0.0, 2.0, 0.0, 2.0], dtype=float)
    c0 = np.array([[0.0], [1.5], [0.0], [0.0]], dtype=float)  # resolves pair (0,1), cost 1.0
    c1 = np.array([[0.0], [0.0], [0.0], [1.5]], dtype=float)  # resolves pair (2,3), cost 1.0
    c2 = np.array([[0.0], [1.5], [0.0], [1.5]], dtype=float)  # resolves both, cost 2.8

    res = en.minimal_observable_supply(
        base_obs,
        targets,
        [c0, c1, c2],
        costs=np.array([1.0, 1.0, 2.8]),
        observable_names=("m_pair1", "m_pair2", "m_expensive_both"),
    )
    _expect(res.unresolved_pairs_before == 2, "Expected 2 unresolved base pairs")
    _expect(res.selected_indices == (0, 1), f"Expected optimal (0, 1), got {res.selected_indices}")
    _expect(abs(res.total_cost - 2.0) < 1e-12, "Expected optimal cost 2.0")
    _expect(res.fully_resolved and res.optimality_certified, "Expected exact certified resolution")
    _expect(res.to_envelope()["BAR_INCREMENT"] == 0, "BAR_INCREMENT must remain 0")


def test_syn02_joint_nullspace_defect_and_permutation_invariance() -> None:
    # SYN-02 & Section 19.1 orthogonal permutation invariance
    A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    B_visible = np.array([[1.0, -2.0, 0.0]], dtype=float)
    B_hidden = np.array([[0.0, 0.0, 3.0]], dtype=float)

    vis = en.joint_nullspace_defect(A, B_visible)
    hid = en.joint_nullspace_defect(A, B_hidden)
    _expect(vis.numerically_resolved and vis.relative_defect <= 1e-12, "Visible target should be resolved")
    _expect((not hid.numerically_resolved) and abs(hid.relative_defect - 1.0) < 1e-12, "Nullspace target must have defect 1.0")

    P = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    perm_hid = en.joint_nullspace_defect(A @ P, B_hidden @ P)
    _expect(abs(hid.relative_defect - perm_hid.relative_defect) < 1e-12, "Relative defect must be invariant under permutation")


def test_conditional_fibre_refinement_and_equivalence_partition() -> None:
    rng = np.random.default_rng(20261229)
    Z = rng.normal(size=(120, 2))
    W = rng.normal(size=(120, 2))
    Y = 1.5 * Z[:, 0] + 2.2 * W[:, 0] + rng.normal(0.0, 0.1, size=120)
    groups = [f"DONOR_{i // 10:02d}" for i in range(120)]

    ref = en.conditional_fibre_refinement(Z, W, Y, groups=groups, n_folds=6)
    _expect(ref.refinement_positive and ref.delta_risk > 1.0, f"Expected strong positive Delta R, got {ref}")

    eq = en.observational_equivalence_partition(
        np.array([[0, 0], [0, 0], [1, 1], [1, 1]]),
        np.array([0.0, 1.0, 2.0, 2.0]),
    )
    _expect(eq.n_classes == 2 and eq.ambiguous_class_count == 1 and not eq.pure_partition, "Expected 1 ambiguous equivalence class")


def test_syn03_hidden_rule_bayes_ceiling_and_hypercube_assouad() -> None:
    # SYN-03: 50/50 ambiguous hidden rule gives Bayes ceiling 0.50; clear rule gives 1.0
    Z_amb = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)
    Y_amb = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=int)
    res_amb = en.hidden_rule_bayes_ceiling(Z_amb, Y_amb, observed_decoder_accuracy=0.49)
    _expect(abs(res_amb.bayes_optimal_accuracy - 0.50) < 1e-12, "Expected Bayes ceiling 0.50")
    _expect(res_amb.dominant_limitation == "OBSERVATIONALLY_UNDERDETERMINED_HIDDEN_RULE", "Expected hidden-rule limitation")

    # EN-ALG-30: Identical neighbor histograms -> affinity 1.0 -> Hamming risk LB = d/2
    h_minus = [np.array([50.0, 50.0]), np.array([30.0, 70.0])]
    h_plus = [np.array([50.0, 50.0]), np.array([70.0, 30.0])]
    hyp = en.hypercube_affinity_risk_audit(h_minus, h_plus)
    # Coord 0 TV=0 -> Aff=1.0; Coord 1 TV=0.4 -> Aff=0.6 -> LB = 0.5*(1.0 + 0.6) = 0.8
    _expect(abs(hyp.hamming_risk_lower_bound - 0.8) < 1e-12, f"Expected Assouad LB 0.8, got {hyp.hamming_risk_lower_bound}")


def test_deadline_inversion_no_extrapolation_and_syn04_nonlinear_folding() -> None:
    # EN-ALG-31: Threshold 0.90 never reached -> NOT_REACHED without extrapolation
    durs = np.array([0.5, 1.0, 2.0, 4.0], dtype=float)
    vals = np.array([0.55, 0.68, 0.79, 0.84], dtype=float)
    dl_unmet = en.observation_deadline_inversion(durs, vals, threshold_alpha=0.90, lower_confidence_band=vals - 0.05)
    _expect(dl_unmet.point_status == "NOT_REACHED" and dl_unmet.t_min_point is None, "Must not extrapolate unreached deadline")
    _expect(not dl_unmet.extrapolated, "Extrapolated flag must stay False")

    dl_met = en.observation_deadline_inversion(durs, vals, threshold_alpha=0.75, lower_confidence_band=vals - 0.06)
    _expect(dl_met.t_min_point == 2.0 and dl_met.t_certified_lower_band == 4.0, "Expected point=2.0 and certified=4.0")

    # SYN-04: F(x) = x^2, G(x) = x away from 0 -> local Jacobian invertible, global ±x ambiguous!
    states = np.array([[-2.0], [-1.0], [1.0], [2.0]], dtype=float)
    gap = en.nonlinear_identifiability_gap(
        states,
        obs_fn=lambda x: x * x,
        target_fn=lambda x: x,
        collision_epsilon=1e-9,
        target_ambiguity_floor=1.0,
    )
    _expect(gap.locally_identifiable_globally_ambiguous, "Expected locally identifiable yet globally ambiguous folding")
    _expect(gap.empirical_global_diameter_lower_bound >= 4.0 - 1e-9, "Expected diameter >= 4.0 from x=-2 vs x=+2")
    _expect(not gap.global_uniqueness_certified, "Global uniqueness must remain False")

    with pytest.raises(ValueError):
        _ = en.joint_nullspace_defect(np.ones((2, 3)), np.ones((1, 4)))
