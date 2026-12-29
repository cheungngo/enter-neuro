"""Tests for EN-ALG-69 Irregular-Time GLS Polynomial Drift Annihilator (Section 15.5 & SYN-18)."""

from __future__ import annotations

import numpy as np
import pytest
import enter_neuro as en


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_section_19_1_abba_linear_drift_and_syn18_irregular_quadratic_gls() -> None:
    # Section 15.5 & 19.1 exact ABBA recovery
    t = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
    s = np.array([1.0, -1.0, -1.0, 1.0], dtype=float)
    w = en.polynomial_drift_annihilator(t, s, degree=1)
    _expect(np.allclose(w, np.array([0.25, -0.25, -0.25, 0.25])), f"Expected 0.25*(1,-1,-1,1), got {w}")
    _expect(np.isclose(float(w.sum()), 0.0) and np.isclose(float(w @ t), 0.0) and np.isclose(float(w @ s), 1.0), "Constraints violated")

    # SYN-18: Irregular timestamps with severe quadratic drift + AR(1) noise covariance
    t_irreg = np.array([0.0, 0.8, 1.9, 3.4, 5.2, 7.5], dtype=float)
    s_irreg = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0], dtype=float)
    idx_diff = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :])
    cov_ar1 = 0.5 ** idx_diff
    w_gls = en.polynomial_drift_annihilator(t_irreg, s_irreg, degree=2, covariance=cov_ar1)

    true_effect = 2.75
    severe_drift = 100.0 - 45.0 * t_irreg + 18.0 * (t_irreg**2)
    observed_y = true_effect * s_irreg + severe_drift
    estimated = float(w_gls @ observed_y)
    _expect(abs(estimated - true_effect) < 1e-9, f"Expected exact quadratic drift annihilation to 2.75, got {estimated}")

    # Contrast collinear with linear time must raise ValueError
    with pytest.raises(ValueError):
        _ = en.polynomial_drift_annihilator(t, 2.0 * t + 1.0, degree=1)
