"""EN-ALG-69: Irregular-Time GLS Polynomial Drift Annihilator (Mind-Obs-A/B generalization)."""

from __future__ import annotations

import numpy as np


def polynomial_drift_annihilator(
    times: np.ndarray,
    contrast: np.ndarray,
    *,
    degree: int = 1,
    covariance: np.ndarray | None = None,
) -> np.ndarray:
    """EN-ALG-69 (Section 15.5 reference contract): Minimum-variance polynomial-drift-cancelling weights."""
    t_arr = np.asarray(times, dtype=float)
    s_arr = np.asarray(contrast, dtype=float)

    if t_arr.ndim != 1 or t_arr.shape != s_arr.shape:
        raise ValueError("Invalid time or contrast shape")
    if not np.isfinite(t_arr).all() or not np.isfinite(s_arr).all():
        raise ValueError("Non-finite inputs")
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or degree < 0:
        raise ValueError("Invalid polynomial degree")

    n = t_arr.size
    if n < int(degree) + 2:
        raise ValueError("Insufficient observations")

    centered = t_arr - float(t_arr.mean())
    scale = float(np.max(np.abs(centered)))
    if scale > 0.0:
        centered = centered / scale

    polynomial = np.vander(centered, N=int(degree) + 1, increasing=True)
    A = np.column_stack([polynomial, s_arr])

    if int(np.linalg.matrix_rank(A)) < A.shape[1]:
        raise ValueError("Contrast confounded with drift")

    if covariance is None:
        cov = np.eye(n, dtype=float)
    else:
        cov = np.asarray(covariance, dtype=float)
    if cov.shape != (n, n):
        raise ValueError("Invalid covariance shape")
    if not np.isfinite(cov).all() or not np.allclose(cov, cov.T):
        raise ValueError("Invalid covariance")

    _ = np.linalg.cholesky(cov)

    b = np.zeros(int(degree) + 2, dtype=float)
    b[-1] = 1.0

    inv_weighted_a = np.linalg.solve(cov, A)
    gram = A.T @ inv_weighted_a
    weights = inv_weighted_a @ np.linalg.solve(gram, b)

    if not np.allclose(A.T @ weights, b, atol=1e-9):
        raise ArithmeticError("Drift constraints not satisfied")

    return weights
