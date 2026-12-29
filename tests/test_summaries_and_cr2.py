"""Tests for window summaries, donor pseudobulk, Bell-McCaffrey CR2, and Huber IRLS."""

from __future__ import annotations

import numpy as np
from scipy import stats

import enter_neuro as en


def test_donor_pseudobulk_and_cr2_controls_pseudoreplication() -> None:
    """Verify CR2 prevents catastrophic p-value inflation when within-donor ICC is high."""
    rng = np.random.default_rng(12345)
    n_donors = 10
    reps_per_donor = 25
    donor_ids: list[str] = []
    group: list[float] = []
    y_list: list[float] = []

    # Pure null between groups, strong random donor intercept (ICC ~ 0.92)
    for d in range(n_donors):
        is_case = 1.0 if d >= (n_donors // 2) else 0.0
        donor_effect = rng.normal(0.0, 2.0)
        for _ in range(reps_per_donor):
            donor_ids.append(f"D{d:02d}")
            group.append(is_case)
            y_list.append(donor_effect + rng.normal(0.0, 0.4))

    X = np.column_stack([np.ones(len(y_list)), np.asarray(group)])
    y = np.asarray(y_list)

    # Naive OLS ignoring donor clustering falsely yields tiny SE & inflated t-stat
    beta_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    resid_ols = y - X @ beta_ols
    s2_ols = float(np.sum(resid_ols ** 2) / (len(y) - 2))
    se_naive = float(np.sqrt(s2_ols * np.linalg.inv(X.T @ X)[1, 1]))
    p_naive = float(2.0 * stats.t.sf(abs(beta_ols[1] / se_naive), df=len(y) - 2))

    # Standalone Bell-McCaffrey CR2
    cr2 = en.donor_clustered_token_ols(X, y, donor_ids, prefer_enter_cell=False).value
    se_cr2 = cr2.se[1].unwrap()
    p_cr2 = cr2.p_value[1].unwrap()
    df_cr2 = cr2.df_satterthwaite[1].unwrap()

    if se_cr2 <= 2.5 * se_naive:
        raise AssertionError(f"CR2 SE ({se_cr2}) failed to account for donor ICC vs naive ({se_naive}).")
    if p_cr2 <= p_naive or p_cr2 < 0.05:
        raise AssertionError(f"CR2 p-value ({p_cr2}) failed null control under donor clustering.")
    if df_cr2 > float(n_donors - 1):
        raise AssertionError(f"Satterthwaite df ({df_cr2}) exceeded G-1 ({n_donors - 1}).")


def test_cr2_fails_closed_on_insufficient_donors_and_rank_deficiency() -> None:
    X_small = np.column_stack([np.ones(6), np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0])])
    y_small = np.array([1.0, 1.2, 2.0, 2.1, 1.9, 1.1])
    # Only 3 unique donors (< k + 2 = 4)
    res_few = en.donor_clustered_token_ols(
        X_small, y_small, ["D1", "D1", "D2", "D2", "D3", "D3"], prefer_enter_cell=False
    ).value
    if not res_few.p_value[1].is_missing:
        raise AssertionError("Expected missing p_value for < k+2 donors.")
    if en.NeuroMissingReason.INSUFFICIENT_DONORS not in res_few.p_value[1].reasons:
        raise AssertionError("Expected INSUFFICIENT_DONORS reason.")

    # Rank-deficient collinear column
    X_col = np.column_stack([np.ones(10), np.ones(10)])
    res_rank = en.donor_clustered_token_ols(
        X_col, np.arange(10, dtype=float), [f"D{i}" for i in range(10)], prefer_enter_cell=False
    ).value
    if en.NeuroMissingReason.RANK_DEFICIENT_DESIGN not in res_rank.se[0].reasons:
        raise AssertionError("Expected RANK_DEFICIENT_DESIGN reason.")


def test_huber_confounder_residualize_and_fail_closed_guards() -> None:
    # Fail closed on n < 6 (never return un-residualized raw y)
    short = en.huber_confounder_residualize(np.arange(5, dtype=float), np.arange(5, dtype=float))
    if not short.is_missing or en.NeuroMissingReason.INSUFFICIENT_DONORS not in short.reasons:
        raise AssertionError("Huber residualization must fail closed when n < 6.")

    # Fail closed on zero-variance confounder
    const_c = en.huber_confounder_residualize(np.arange(10, dtype=float), np.ones(10))
    if not const_c.is_missing or en.NeuroMissingReason.CONFOUNDER_DEGENERACY not in const_c.reasons:
        raise AssertionError("Huber residualization must fail closed on constant confounder.")

    # Resist extreme outlier leverage while removing linear confounder
    rng = np.random.default_rng(99)
    conf = np.linspace(-2.0, 2.0, 30)
    true_signal = np.sin(np.linspace(0.0, 4.0 * np.pi, 30)) * 0.2
    y = 3.5 * conf + true_signal
    y_outlier = y.copy()
    y_outlier[0] += 25.0  # Massive outlier leverage point
    res_lifted = en.huber_confounder_residualize(y_outlier, conf)
    resid = res_lifted.unwrap()
    # Correlation over the 29 clean points against confounder should be near zero
    clean_corr = float(np.corrcoef(resid[1:], conf[1:])[0, 1])
    if abs(clean_corr) > 0.15:
        raise AssertionError(f"Huber IRLS failed to strip confounder under outlier: r={clean_corr}")


def test_window_summary_and_donor_aggregation() -> None:
    adapter = en.BraintokenAdapter.load("human", force_reference=True)
    rng = np.random.default_rng(77)
    summaries = []
    for w in range(2):
        sig = rng.normal(0.0, 20e-6, size=(8, 64))
        win = adapter.prepare("human/eeg", sig, fs=128.0)
        toks = adapter.encode(win)
        summaries.append(
            en.summarize_encoded_window(toks, donor_id="SUBJ_A", session_id=f"S{w}", adapter=adapter).value
        )
    pb = en.aggregate_donor_pseudobulk(summaries)
    if len(pb) != 1 or pb[0].total_tokens != 16:
        raise AssertionError("Unexpected pseudobulk count or token total.")
    if not pb[0].mean_codebook_entropy.is_present:
        raise AssertionError("Expected observed mean_codebook_entropy.")
