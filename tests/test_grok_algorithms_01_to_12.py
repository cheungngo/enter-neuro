"""Verification tests for enter.grok.me-inspired algorithms EN-ALG-01 through EN-ALG-12."""

from __future__ import annotations

import json
import math

import numpy as np

import enter_neuro as en


def _check_grok_envelope(payload: dict) -> None:
    dumped = json.dumps(payload, allow_nan=False)
    if "NaN" in dumped or "Infinity" in dumped:
        raise AssertionError("Non-RFC8259 float leaked into JSON.")
    if payload["bar_increment"] != 0:
        raise AssertionError("BAR_INCREMENT must be 0.")
    if payload["is_premise"] is not False:
        raise AssertionError("is_premise must be False.")
    if payload["transfer_status"] != "ANALOGY_DECLARED":
        raise AssertionError("transfer_status must be ANALOGY_DECLARED.")


def test_catalog_has_all_24_algorithms_and_11_bridges() -> None:
    if len(en.GROK_ALGORITHM_CATALOG) != 24:
        raise AssertionError("Expected 24 algorithms in GROK_ALGORITHM_CATALOG.")
    if len(en.EMERGENCE_BRIDGE_CATALOG) != 11:
        raise AssertionError("Expected 11 bridges in EMERGENCE_BRIDGE_CATALOG.")
    ids = [a["id"] for a in en.GROK_ALGORITHM_CATALOG]
    if ids != [f"EN-ALG-{i:02d}" for i in range(1, 25)]:
        raise AssertionError(f"Unexpected IDs: {ids}")


def test_en_alg_01_to_04_readout_and_fibres() -> None:
    rng = np.random.default_rng(101)
    ql = rng.standard_normal((40, 8))
    comp = rng.normal(0.0, 0.05, size=(40, 8))
    pq = ql + comp
    # Target driven purely by quantized record -> DESTRUCTIVE_RECORD_SUFFICIENT
    r01_ok = en.destructive_readout_vs_decoder_audit(pq, ql, 2.0 * ql[:, 0]).value
    _check_grok_envelope(r01_ok.to_dict())
    if r01_ok.interface_status != "DESTRUCTIVE_RECORD_SUFFICIENT":
        raise AssertionError(f"Expected DESTRUCTIVE_RECORD_SUFFICIENT, got {r01_ok.interface_status}")

    # Target hidden purely in discarded complement -> COMPLEMENT_LEAKAGE_OBSTRUCTED
    r01_bad = en.destructive_readout_vs_decoder_audit(pq, ql, 5.0 * comp[:, 0]).value
    if r01_bad.interface_status != "COMPLEMENT_LEAKAGE_OBSTRUCTED":
        raise AssertionError("Expected COMPLEMENT_LEAKAGE_OBSTRUCTED when target lives in complement.")

    # EN-ALG-02: Fibre ambiguity R4 vs R0
    x_obs = np.linspace(0.0, 5.0, 20)
    r02_exact = en.observational_fibre_ambiguity_audit(x_obs, 2.0 * x_obs, fibre_epsilon=0.01).value
    _check_grok_envelope(r02_exact.to_dict())
    if r02_exact.hierarchy_tier != "R4_EXACT_FIBRE_FACTORIZATION":
        raise AssertionError(f"Expected R4, got {r02_exact.hierarchy_tier}")

    obs_collided = np.zeros((10, 2))
    tgt_divergent = np.linspace(-5.0, 5.0, 10)
    r02_blind = en.observational_fibre_ambiguity_audit(obs_collided, tgt_divergent, fibre_epsilon=0.1).value
    if r02_blind.hierarchy_tier != "R0_FIBRE_BLIND_AMBIGUITY":
        raise AssertionError(f"Expected R0 blind ambiguity, got {r02_blind.hierarchy_tier}")

    # EN-ALG-03: Uncoupled marginals span negative-to-positive covariance
    r03 = en.ancillary_marginal_joint_fibre_defect(np.arange(10, dtype=float), np.arange(10, dtype=float)).value
    _check_grok_envelope(r03.to_dict())
    if r03.frechet_min_covariance.unwrap() >= 0.0 or r03.frechet_max_covariance.unwrap() <= 0.0:
        raise AssertionError("Non-degenerate marginals must allow both negative and positive joint covariance.")
    if r03.sign_identifiable_from_marginals_alone:
        raise AssertionError("Coupling sign cannot be identified from marginals alone.")

    # EN-ALG-04: X-Enter orbit closure
    r04 = en.positive_orbit_readout_closure_test(np.array([[1.0, 1.0001, 0.9999], [3.0, 3.0002, 2.9998]])).value
    _check_grok_envelope(r04.to_dict())
    if r04.closure_verdict != "SEPARATES_CONTRAST_MODULO_GAUGE":
        raise AssertionError(f"Unexpected orbit verdict {r04.closure_verdict}")


def test_en_alg_05_to_08_clocks_and_holonomy() -> None:
    # EN-ALG-05: Exact (D-1)/D = 0.75 at D=4 from conjectures.html workbench!
    r05 = en.cyclic_clock_orbit_ceiling_audit(np.zeros(20), orbit_dimension_d=4).value
    _check_grok_envelope(r05.to_dict())
    if abs(r05.theoretical_orbit_fraction - 0.75) > 1e-12 or r05.exceeds_noiseless_ceiling:
        raise AssertionError("D=4 cyclic clock must equal exact 0.75 ceiling.")

    # EN-ALG-06: Two-rate coprime clock dealiasing beats single-rate aliasing
    # Frequency 12 Hz aliases to 0 Hz on a single 12 Hz clock, but 12 Hz + 17 Hz resolves it!
    r06 = en.two_rate_coprime_clock_dealiasing(np.array([12.0]), rate_a_hz=12.0, rate_b_hz=17.0).value
    _check_grok_envelope(r06.to_dict())
    if not r06.dealiased_identifiable:
        raise AssertionError("Coprime 12 Hz + 17 Hz two-rate clock should de-alias 12 Hz mode.")

    # EN-ALG-07: Smooth 3-turn circle vs undersampled Nyquist slip
    theta_smooth = np.linspace(0.0, 6.0 * math.pi, 121)
    r07_ok = en.periodic_winding_ambiguity_detector(
        np.column_stack([np.cos(theta_smooth), np.sin(theta_smooth)])
    ).value
    _check_grok_envelope(r07_ok.to_dict())
    if not r07_ok.winding_uniquely_resolved or abs(r07_ok.net_winding_number.unwrap() - 3.0) > 1e-6:
        raise AssertionError(f"Expected exact winding 3.0, got {r07_ok.to_dict()}")

    theta_undersampled = np.linspace(0.0, 6.0 * math.pi, 7)
    r07_slip = en.periodic_winding_ambiguity_detector(
        np.column_stack([np.cos(theta_undersampled), np.sin(theta_undersampled)])
    ).value
    if r07_slip.winding_uniquely_resolved:
        raise AssertionError("Undersampled >0.75*pi jumps must flag Nyquist branch slip.")

    # EN-ALG-08: Flat orthogonal loop vs curved rank-mixed loop holonomy
    rng = np.random.default_rng(88)
    v0 = rng.standard_normal((16, 4))
    q1, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    q2, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    r08_flat = en.conical_collar_holonomy_audit([v0, v0 @ q1, v0 @ q2]).value
    _check_grok_envelope(r08_flat.to_dict())
    if not r08_flat.flat_connection_compatible or r08_flat.holonomy_frobenius_defect.unwrap() > 1e-9:
        raise AssertionError("Exact orthogonal cycle must have zero holonomy defect.")


def test_en_alg_09_to_12_channels_and_thermal_workbenches() -> None:
    # EN-ALG-09: Math01-C rank-2 parity minimum (d=8 -> 4, d=9 -> (9+3)/2 = 6) & Red06-K deficit
    ids = np.arange(80, dtype=np.int16).reshape(10, 8)
    r09_even = en.codebook_saturation_and_branch_floor(ids, dimension_d=8, rank_cap_k=4).value
    r09_odd = en.codebook_saturation_and_branch_floor(ids, dimension_d=9, rank_cap_k=4).value
    _check_grok_envelope(r09_odd.to_dict())
    if r09_even.rank_two_coordinate_min != 4 or r09_odd.rank_two_coordinate_min != 6:
        raise AssertionError("Math01-C rank-2 minimum failed parity formula.")
    # For d=9, k=4: r = 1, orthogonal deficit = 1*(4-1)/81 = 3/81
    if abs(r09_odd.orthogonal_deficit - (3.0 / 81.0)) > 1e-12:
        raise AssertionError("Red06-K orthogonal deficit mismatch.")

    # EN-ALG-10: Exact worked values from conjectures.html (d=2, p_small=0.70, p_large=0.25 -> 0.525 vs 0.1875)
    r10 = en.epoch_loss_replacement_pilot(
        code_dimension_d=2, small_reach_loss_p=0.70, large_reach_loss_p=0.25, empirical_small_reach_error=0.55
    ).value
    _check_grok_envelope(r10.to_dict())
    if abs(r10.replacement_weight - 0.75) > 1e-12 or abs(r10.small_reach_optimal_error - 0.525) > 1e-12:
        raise AssertionError(f"Series-I-IB epoch pilot formula mismatch: {r10.to_dict()}")
    if not r10.empirical_error_respects_floor.unwrap():
        raise AssertionError("0.55 >= 0.525 should respect floor.")

    # EN-ALG-11: Exact worked values from conjectures.html (N=8, m=3 -> 0.375) + overfitting leak flag
    r11 = en.finite_history_memory_ceiling(
        n_history_labels=8, accessible_classical_symbols_m=3, claimed_empirical_accuracy=0.85, n_eval_trials=200
    ).value
    _check_grok_envelope(r11.to_dict())
    if abs(r11.exact_success_ceiling - 0.375) > 1e-12 or not r11.side_channel_leakage_suspected:
        raise AssertionError("Accuracy 0.85 >> 0.375 ceiling must flag side-channel leakage.")

    # EN-ALG-12: En-Thermal-A..E & Math03-C/D (N=1 -> tail 2^{-M}; reset_error < q infeasible)
    thresh_eta = 3.0 - 2.0 * math.sqrt(2.0)
    r12_below = en.thermal_energy_reset_recovery_frontier(
        transmissivity_eta=thresh_eta - 0.02,
        thermal_population_q=0.0,
        mean_excitation_n=1.0,
        cutoff_m=4,
        proposed_reset_error=0.0,
    ).value
    r12_infeas = en.thermal_energy_reset_recovery_frontier(
        transmissivity_eta=0.5,
        thermal_population_q=0.25,
        mean_excitation_n=1.0,
        cutoff_m=4,
        proposed_reset_error=0.10,
    ).value
    _check_grok_envelope(r12_below.to_dict())
    if r12_below.beats_half_threshold_met:
        raise AssertionError("Below 3 - 2*sqrt(2) at q=0 must not beat 1/2.")
    if abs(r12_below.cutoff_tail_at_m - (2.0 ** -4)) > 1e-12:
        raise AssertionError("Math03-C N=1 tail must equal 2^{-M}.")
    if r12_infeas.reset_budget_feasible:
        raise AssertionError("En-Thermal-E / Math03-D: reset_error=0.10 < q=0.25 must be infeasible.")
