"""Tests for EN-ALG-57..68, 70..72, 77, 78 Multimodal & Uncertainty families (SYN-15..17)."""

from __future__ import annotations

import numpy as np
import pytest
import enter_neuro as en


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_syn15_scheduled_ancestors_contracts_coupling_lp_and_synergy() -> None:
    # SYN-15: Future/forbidden ancestor detected; cycle raises ValueError
    edges = [("raw_eeg", "token_enc"), ("future_reward_label", "norm_stats"), ("norm_stats", "token_enc"), ("token_enc", "pred")]
    ts = {"raw_eeg": 0.0, "future_reward_label": 5.0, "norm_stats": 1.0, "token_enc": 1.0, "pred": 2.0}
    anc = en.scheduled_ancestor_audit(
        edges, target_node="pred", forbidden_nodes=("future_reward_label",), node_timestamps=ts
    )
    _expect((not anc.schedule_clean) and ("future_reward_label" in anc.forbidden_ancestors_found), f"Expected leakage detection: {anc}")
    _expect("future_reward_label" in anc.future_timestamp_ancestors, "Must flag future timestamp ancestor")

    with pytest.raises(ValueError):
        _ = en.scheduled_ancestor_audit([("A", "B"), ("B", "A")], target_node="B")

    # EN-ALG-58: Observation contract mismatch detection
    c1 = en.ObservationContract("C1", ("tokens",), ("y",), "RESET", (), 0, False, False)
    c2 = en.ObservationContract("C2", ("tokens",), ("y",), "PERSISTENT", (), 0, True, False)
    bnd = en.observation_boundary_audit(c1, c2)
    _expect((not bnd.contracts_equivalent) and set(bnd.mismatched_dimensions) == {"memory_policy", "allows_subject_identity"}, f"Unexpected bnd: {bnd}")

    # EN-ALG-59: Fréchet-Kantorovich LP on uniform [0.5, 0.5] marginals with identity cost [[1,0],[0,1]] -> min 0.0, max 1.0
    lp = en.multimodal_coupling_bounds(np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.eye(2))
    _expect(lp.lp_converged and abs(lp.f_min - 0.0) < 1e-9 and abs(lp.f_max - 1.0) < 1e-9 and abs(lp.independent_product_f - 0.5) < 1e-9, f"Unexpected LP: {lp}")

    # EN-ALG-60: Cross-modal synergy
    syn = en.cross_modal_redundancy_synergy(baseline_risk_r0=1.0, risk_a=0.80, risk_b=0.80, risk_ab=0.40)
    _expect(syn.regime == "SYNERGISTIC_SUPERADDITIVE_GAIN" and abs(syn.interaction_s_ab - 0.20) < 1e-12, f"Unexpected synergy: {syn}")


def test_directionality_overlap_nonuniqueness_and_matched_intervention() -> None:
    rng = np.random.default_rng(20261229)
    n = 180
    x = rng.normal(size=n)
    y = np.zeros(n, dtype=float)
    for t in range(1, n):
        y[t] = 0.2 * y[t - 1] + 0.85 * x[t - 1] + rng.normal(0.0, 0.2)
    tdc = en.temporal_directionality_controls(x, y, lag_tau=1)
    _expect(tdc.directional_predictive_advantage and not tdc.causal_identification_established, f"Unexpected TDC: {tdc}")

    # EN-ALG-62: Matched vs shifted target overlap
    Xs = rng.normal(0.0, 1.0, size=(120, 3))
    Xt_near = rng.normal(0.1, 1.0, size=(100, 3))
    Xt_far = rng.normal(5.0, 1.0, size=(100, 3))
    ov_near = en.population_overlap_audit(Xs, Xt_near)
    ov_far = en.population_overlap_audit(Xs, Xt_far)
    _expect(ov_near.overlap_adequate and not ov_far.overlap_adequate, f"Expected near adequate & far inadequate: {ov_near} vs {ov_far}")

    # EN-ALG-63: Two distinct mechanisms giving identical observable predictions
    ref = np.array([1.0, 2.0, 3.0])
    mna = en.mechanism_nonuniqueness_audit(
        [np.array([1.0, 2.0, 3.0]), np.array([1.01, 1.99, 3.0]), np.array([5.0, 5.0, 5.0])],
        ref,
        candidate_mechanism_quantities=[0.1, 0.9, 0.5],
        epsilon_obs=0.05,
    )
    _expect(
        mna.acceptable_model_indices == (0, 1)
        and mna.ambiguous_within_family
        and mna.mechanism_diameter is not None
        and abs(mna.mechanism_diameter - 0.8) < 1e-12,
        f"Unexpected MNA: {mna}",
    )

    # EN-ALG-64: Matched computational intervention contrast
    y0 = rng.normal(0.5, 0.1, size=40)
    y1 = y0 + 0.35 + rng.normal(0.0, 0.05, size=40)
    mic = en.matched_intervention_contrast(y0, y1)
    _expect(mic.mean_contrast_delta > 0.30 and mic.paired_t_pvalue < 1e-6 and mic.sign_flip_perm_pvalue < 0.01, f"Unexpected MIC: {mic}")


def test_syn16_manski_syn17_cluster_neff_exchangeability_portfolio_replication_netm_aasd() -> None:
    # EN-ALG-65: Participant overlap and adjacent window contamination caught
    ex_bad = en.hierarchical_exchangeability_audit(
        ["P1", "P2"],
        ["P2", "P3"],
        train_window_intervals=[("REC1", 0.0, 2.0)],
        test_window_intervals=[("REC1", 1.5, 3.5)],
    )
    _expect((not ex_bad.exchangeability_valid) and ex_bad.overlapping_participants == ("P2",) and ex_bad.adjacent_window_contaminations == 1, f"Unexpected ex_bad: {ex_bad}")

    # SYN-17: Section 12 exact worked formula: 100 clusters x 1000 windows, rho = 0.2 -> N_eff = 100000 / 200.8
    neff = en.cluster_effective_sample_size(n_clusters=100, cluster_size_m=1000, intraclass_correlation_rho=0.2)
    _expect(abs(neff.effective_sample_size - (100000.0 / 200.8)) < 1e-9, f"Expected 498.007968, got {neff.effective_sample_size}")

    # SYN-16: Manski worst-case bounds on [0, 1] with 20% missing and mu_obs = 0.75 -> [0.60, 0.80]
    arr = np.array([0.75, 0.75, 0.75, 0.75, np.nan], dtype=float)
    manski = en.missingness_sensitivity_envelope(arr, bound_a=0.0, bound_b=1.0)
    _expect(np.isclose(manski.manski_lower_bound, 0.60) and np.isclose(manski.manski_upper_bound, 0.80), f"Unexpected Manski bounds: {manski}")

    # EN-ALG-68: Groupwise calibration marks tiny group INSUFFICIENT_SUPPORT
    probs = np.array([0.9] * 10 + [0.1] * 10 + [0.8, 0.2, 0.7], dtype=float)
    lbls = np.array([1] * 10 + [0] * 10 + [1, 0, 1], dtype=float)
    grps = ["SITE_BIG"] * 20 + ["SITE_TINY"] * 3
    cal = en.groupwise_calibration_shift(probs, lbls, grps, min_group_size=8)
    _expect(cal.group_ece["SITE_TINY"] == "INSUFFICIENT_SUPPORT" and isinstance(cal.group_ece["SITE_BIG"], float), f"Unexpected group ECE: {cal}")

    # EN-ALG-70: Convex e-process portfolio
    E_streams = np.array([[1.0, 4.0, 30.0], [1.0, 2.0, 14.0]], dtype=float)
    port = en.sequential_evidence_portfolio(E_streams, alpha=0.05)
    _expect(port.rejects_null_at_alpha and abs(port.terminal_portfolio_e - 22.0) < 1e-12, f"Unexpected portfolio: {port}")

    # EN-ALG-71: Nested participant bootstrap variance share
    rng = np.random.default_rng(20261229)
    p_ids: list[str] = []
    s_ids: list[str] = []
    vals: list[float] = []
    for p_idx in range(10):
        p_eff = float(p_idx) * 1.5
        for s_idx in range(2):
            for _ in range(4):
                p_ids.append(f"P{p_idx:02d}")
                s_ids.append(f"S{s_idx}")
                vals.append(p_eff + float(rng.normal(0.0, 0.05)))
    nup = en.nested_uncertainty_propagation(np.asarray(vals), p_ids, s_ids, n_bootstrap=100)
    _expect(nup.participant_var_share > 0.95 and nup.ci95_lower < nup.point_estimate < nup.ci95_upper, f"Unexpected NUP: {nup}")

    # EN-ALG-72: Replication consistency & estimand mismatch refusal
    rep = en.replication_consistency_audit(np.array([0.42, 0.39, 0.44]), np.array([0.08, 0.07, 0.09]), estimand_labels=["AUC", "AUC", "AUC"])
    _expect(rep.sign_consistent and rep.i_squared_percent < 10.0, f"Unexpected replication result: {rep}")
    with pytest.raises(ValueError):
        _ = en.replication_consistency_audit(np.array([0.4, 0.5]), np.array([0.1, 0.1]), estimand_labels=["AUC", "R2"])

    # EN-ALG-77: NETM asymmetric transfer & cross-task refusal
    netm = en.neural_evidence_transport_matrix(np.array([[0.90, 0.60], [0.85, 0.88]]), cohort_names=("A", "B"))
    _expect(netm.max_asymmetry_gap > 0.20, f"Expected asymmetric transfer gap: {netm}")
    with pytest.raises(ValueError):
        _ = en.neural_evidence_transport_matrix(np.eye(2), cohort_names=("A", "B"), task_identifiers=("T1", "T2"))

    # EN-ALG-78: AASD selective risk strictly improves over full risk when uncertainty predicts loss
    u_c = rng.uniform(0.0, 1.0, size=(80, 2))
    l_c = 0.8 * u_c[:, 0] + 0.02 * rng.uniform(size=80)
    u_e = rng.uniform(0.0, 1.0, size=(60, 2))
    l_e = 0.8 * u_e[:, 0] + 0.02 * rng.uniform(size=60)
    aasd = en.ambiguity_aware_selective_decoder(u_c, l_c, u_e, l_e, np.array(["OK"] * 60), target_min_coverage=0.60)
    _expect(aasd.heldout_selective_risk < aasd.heldout_full_risk * 0.75 and "ABSTAIN" in aasd.decisions, f"Expected selective risk drop: {aasd}")
