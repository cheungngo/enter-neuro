"""Tests for EN-ALG-33..40 Temporal Memory & Recovery and SYN-05..SYN-08 benchmarks."""

from __future__ import annotations

import numpy as np
import enter_neuro as en


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_accessible_memory_audit_and_persistent_register_controls() -> None:
    contract = en.ObservationContract(
        contract_id="OBS-UNIT-TEST",
        permitted_inputs=("braintoken_ids",),
        target_outputs=("label",),
        memory_policy="RESET_PER_UNIT",
        permitted_controls=(),
        max_lookahead_steps=0,
        allows_subject_identity=False,
        allows_session_metadata=False,
    )
    leaked = en.complete_accessible_memory_audit(
        contract,
        actual_inputs=("braintoken_ids", "session_id"),
        actual_lookahead_steps=1,
        hidden_state_reset_between_units=False,
        token_only_score=0.60,
        complete_state_score=0.88,
        metadata_only_score=0.80,
    )
    _expect(not leaked.contract_compliant, "Leaked side channels must fail contract compliance")
    _expect("session_id" in leaked.undeclared_channels and leaked.future_leakage_detected, "Must report session_id and lookahead")

    ctrl = en.persistent_register_control(
        reset_state_score=0.55,
        persistent_state_score=0.84,
        declared_classical_memory_score=0.83,
        shuffled_history_score=0.57,
    )
    _expect(abs(ctrl.genuine_temporal_context_gain - 0.27) < 1e-12, "Expected 0.27 genuine temporal context gain")
    _expect(not ctrl.storage_mechanism_uniquely_identified, "Must keep biological storage mechanism claim False")


def test_syn05_delayed_query_and_syn06_query_freshness() -> None:
    # SYN-05: 2-state pre-query classical memory ceiling = 0.75 vs 4-state = 1.00
    dq = en.delayed_query_benchmark(n_trials=5000, rng_seed=20261229)
    _expect(dq.respects_two_state_ceiling, "2-state classical bottleneck must respect 3/4 ceiling")
    _expect(abs(dq.four_state_complete_accuracy - 1.0) < 1e-12, "4-state register must recover 100%")

    # SYN-06: Predictable alternating query schedule fails freshness; random schedule passes
    rng = np.random.default_rng(20261229)
    z_clean = rng.normal(size=(120, 3))
    q_fresh = rng.integers(0, 2, size=120)
    aud_fresh = en.query_freshness_audit(z_clean, q_fresh)
    _expect(aud_fresh.query_fresh_and_unpredictable, f"Expected fresh query to pass, got {aud_fresh}")

    q_alt = np.arange(120, dtype=int) % 2
    z_leaked = np.column_stack([q_alt.astype(float) + rng.normal(0.0, 0.05, size=120), rng.normal(size=(120, 2))])
    aud_leaked = en.query_freshness_audit(z_leaked, q_alt)
    _expect(not aud_leaked.query_fresh_and_unpredictable, "Pre-query leaked alternating schedule must fail freshness")


def test_syn07_population_recovery_weight_inversion_halflife_and_syn08_gramian() -> None:
    # SYN-07: Distributed linear sum across 8 noisy orthogonal components
    rng = np.random.default_rng(20261229)
    X = rng.normal(size=(160, 8))
    y = np.sum(X, axis=1) + rng.normal(0.0, 0.1, size=160)
    pop = en.distributed_population_recovery(X, y, subset_sizes=(1, 4, 8))
    _expect(pop.full_population_r2 > 0.95 and pop.single_channel_mean_r2 < 0.30, f"Unexpected scaling: {pop}")
    _expect(pop.distributed_synergy_gain > 0.65, "Expected strong distributed population synergy")

    # EN-ALG-38: Generating polynomial G(z) = 0.2 + 0.5*z + 0.3*z^2
    z_grid = np.linspace(0.1, 1.0, 6)
    g_vals = 0.2 + 0.5 * z_grid + 0.3 * (z_grid**2)
    inv = en.retained_weight_inversion(z_grid, g_vals, degree=2)
    _expect(inv.polynomial_design_adequate, "Exact quadratic should pass adequacy")
    _expect(np.allclose(inv.recovered_coefficients, [0.2, 0.5, 0.3], atol=1e-9), "Expected exact [0.2, 0.5, 0.3]")

    # EN-ALG-39: Nonmonotonic oscillatory decay half-life
    lags = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=float)
    scores = np.array([0.90, 0.60, 0.72, 0.58, 0.55], dtype=float)  # baseline 0.50 -> G0 = 0.40, half = 0.20 (score 0.70)
    hl = en.temporal_information_half_life(lags, scores, baseline_score=0.50)
    _expect(hl.first_crossing_half_life == 1.0 and hl.sustained_crossing_half_life == 3.0 and hl.is_nonmonotonic, f"Unexpected half-life: {hl}")

    # SYN-08: Multirate observability Gramian where fast EEG sees state 0 and slow fMRI sees state 1
    A_dyn = np.array([[0.95, 0.0], [0.0, 0.98]], dtype=float)
    C_map = {"fast_eeg": np.array([[1.0, 0.0]]), "slow_fmri": np.array([[0.0, 1.0]])}
    sched_both = {"fast_eeg": [0, 1, 2, 3, 4], "slow_fmri": [0, 4]}
    gram_both = en.multirate_observability_gramian(A_dyn, C_map, sched_both)
    _expect(gram_both.fully_observable and gram_both.numerical_rank == 2, "Combined multirate schedule must be rank 2")

    gram_eeg_only = en.multirate_observability_gramian(A_dyn, {"fast_eeg": C_map["fast_eeg"]}, {"fast_eeg": [0, 1, 2, 3, 4]})
    _expect((not gram_eeg_only.fully_observable) and gram_eeg_only.numerical_rank == 1, "Single decoupled channel must have rank 1")
