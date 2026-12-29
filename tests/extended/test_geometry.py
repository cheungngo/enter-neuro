"""Tests for EN-ALG-49..54 Representation Geometry and SYN-12..SYN-13 benchmarks."""

from __future__ import annotations

import numpy as np
import pytest
import enter_neuro as en


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_effective_rank_spectrum_subspace_stability_and_gluing() -> None:
    # EN-ALG-49: 5 distinct rank notions on diag([10, 1, 1, 0])
    X = np.diag([10.0, 1.0, 1.0, 0.0])
    rk = en.effective_rank_spectrum(X)
    _expect(rk.algebraic_max_rank == 4 and rk.numerical_rank == 3, "Expected algebraic=4, numerical=3")
    _expect(1.0 < rk.stable_rank < rk.entropy_effective_rank < 3.0, f"Expected ordered continuous ranks: {rk}")

    # EN-ALG-50: Identical rotated subspace has zero projector spectral distance
    U = np.eye(5, 2)
    V = U @ np.array([[0.6, -0.8], [0.8, 0.6]])
    st = en.spectral_subspace_stability(U, V, singular_values_ref=np.array([5.0, 4.0, 0.5, 0.2, 0.1]))
    _expect(st.projector_spectral_distance < 1e-12 and st.davis_kahan_well_conditioned, f"Expected zero projector distance: {st}")

    # EN-ALG-51: Zero overlap returns INSUFFICIENT_EVIDENCE_NO_OVERLAP (never 0.0 disagreement!)
    no_ov = en.local_global_gluing_audit([np.ones(8), np.zeros(8)], [(0, 8), (8, 16)])
    _expect(
        no_ov.status == "INSUFFICIENT_EVIDENCE_NO_OVERLAP" and no_ov.overlap_disagreement_mse is None,
        "Non-overlapping windows must never report 0.0 disagreement",
    )

    ov_ok = en.local_global_gluing_audit([np.ones(8), np.ones(8) * 1.01], [(0, 8), (4, 12)], disagreement_tolerance=1e-3)
    _expect(ov_ok.status == "EVALUATED" and ov_ok.gluing_consistent, "Consistent overlap must pass")


def test_syn12_procrustes_transport_and_syn13_persistent_cycles_and_commutator() -> None:
    # SYN-12: Exact orthogonal rotation recovered on held-out continuous embeddings; raw int token IDs rejected
    rng = np.random.default_rng(20261229)
    X_all = rng.normal(size=(80, 6))
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    Y_all = X_all @ Q

    tr = en.cross_checkpoint_geometry_transport(X_all[:50], Y_all[:50], X_all[50:], Y_all[50:])
    _expect(tr.heldout_r2_transport > 0.999999 and tr.orthogonality_defect < 1e-12, f"Expected exact orthogonal recovery: {tr}")

    with pytest.raises(TypeError):
        _ = en.cross_checkpoint_geometry_transport(
            np.zeros((10, 4), dtype=int),
            np.zeros((10, 4), dtype=int),
            np.zeros((5, 4), dtype=int),
            np.zeros((5, 4), dtype=int),
        )

    # SYN-13: Noisy circle vs rotated circle has stable top H1 cycle persistence; line has ~0 cycle persistence
    theta = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    circle_a = np.column_stack([np.cos(theta), np.sin(theta)])
    circle_b = np.column_stack([np.cos(theta + 0.3), np.sin(theta + 0.3)]) + rng.normal(0.0, 0.02, size=(24, 2))
    line_c = np.column_stack([np.linspace(-1.0, 1.0, 24), np.zeros(24)])

    cyc_same = en.persistent_cycle_stability(circle_a, circle_b, stability_tolerance=0.20)
    cyc_diff = en.persistent_cycle_stability(circle_a, line_c, stability_tolerance=0.20)
    _expect(cyc_same.cycle_geometry_stable and cyc_same.top_persistence_a > 0.8, f"Circle persistence should be stable: {cyc_same}")
    _expect((not cyc_diff.cycle_geometry_stable) and cyc_diff.top_persistence_b < 1e-6, f"Line must have zero cycle persistence: {cyc_diff}")
    _expect(not cyc_same.biological_oscillator_established, "Must not claim biological oscillator")

    # EN-ALG-54: Linear encoder commutes exactly with temporal block averaging
    sig = rng.normal(size=(4, 64))
    W_enc = rng.normal(size=(4, 3))
    comm_lin = en.multiscale_geometry_commutator(sig, encoder_fn=lambda m: m.T @ W_enc, scale_factor_s=2)
    _expect(comm_lin.approximately_commutes and comm_lin.relative_commutator_defect < 1e-12, "Linear encoder must commute with block average")
