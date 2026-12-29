"""Mondrian split-conformal calibration, selective-risk abstention, and zero-leakage OOF CV."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import stats

from enter_neuro._compat import (
    NeuroFlag,
    NeuroFlagCode,
    NeuroLifted,
    NeuroMissingReason,
    NeuroProvenance,
    NeuroResult,
    sha256_array,
)
from enter_neuro._version import BAR_INCREMENT


@dataclass(frozen=True)
class MondrianConformalReport:
    alpha: float
    target_coverage: float
    empirical_coverage: NeuroLifted[float]
    calibrated_within_tolerance: bool
    group_quantiles: dict[str, float]
    mean_interval_half_width: NeuroLifted[float]
    n_calibration: int
    n_evaluation: int
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "target_coverage": self.target_coverage,
            "empirical_coverage": self.empirical_coverage.to_serializable(),
            "calibrated_within_tolerance": self.calibrated_within_tolerance,
            "group_quantiles": dict(self.group_quantiles),
            "mean_interval_half_width": self.mean_interval_half_width.to_serializable(),
            "n_calibration": self.n_calibration,
            "n_evaluation": self.n_evaluation,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class SelectiveRiskReport:
    full_coverage_brier: NeuroLifted[float]
    selective_80_brier: NeuroLifted[float]
    relative_risk_reduction_80: NeuroLifted[float]
    aurc: NeuroLifted[float]
    coverages: tuple[float, ...]
    risks: tuple[float, ...]
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "full_coverage_brier": self.full_coverage_brier.to_serializable(),
            "selective_80_brier": self.selective_80_brier.to_serializable(),
            "relative_risk_reduction_80": self.relative_risk_reduction_80.to_serializable(),
            "aurc": self.aurc.to_serializable(),
            "coverages": list(self.coverages),
            "risks": list(self.risks),
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class GroupedOOFCVReport:
    n_samples: int
    n_groups: int
    auroc: NeuroLifted[float]
    brier_score: NeuroLifted[float]
    ece_10bin: NeuroLifted[float]
    conformal_q90: NeuroLifted[float]
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_groups": self.n_groups,
            "auroc": self.auroc.to_serializable(),
            "brier_score": self.brier_score.to_serializable(),
            "ece_10bin": self.ece_10bin.to_serializable(),
            "conformal_q90": self.conformal_q90.to_serializable(),
            "bar_increment": self.bar_increment,
        }


def _finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = scores.size
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
    sorted_s = np.sort(scores)
    idx = min(n - 1, max(0, int(math.ceil(level * n)) - 1))
    return float(sorted_s[idx])


def mondrian_split_conformal_calibrate(
    cal_preds: np.ndarray,
    cal_targets: np.ndarray,
    cal_groups: Sequence[str],
    eval_preds: np.ndarray,
    eval_targets: np.ndarray,
    eval_groups: Sequence[str],
    *,
    alpha: float = 0.10,
    claim_id: str = "NEURO-MONDRIAN-CONFORMAL",
) -> NeuroResult[MondrianConformalReport]:
    """Group-conditional (Mondrian) split-conformal calibration across species, sites, or waves."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")
    cp = np.asarray(cal_preds, dtype=np.float64).reshape(-1)
    ct = np.asarray(cal_targets, dtype=np.float64).reshape(-1)
    ep = np.asarray(eval_preds, dtype=np.float64).reshape(-1)
    et = np.asarray(eval_targets, dtype=np.float64).reshape(-1)
    if cp.size != ct.size or len(cal_groups) != cp.size:
        raise ValueError("Calibration arrays and group labels must match in length.")
    if ep.size != et.size or len(eval_groups) != ep.size:
        raise ValueError("Evaluation arrays and group labels must match in length.")

    prov = NeuroProvenance(
        function="enter_neuro.calibration.mondrian_split_conformal_calibrate",
        claim_id=claim_id,
        params={"alpha": alpha, "n_cal": cp.size, "n_eval": ep.size},
        input_digests={"cal_preds": sha256_array(cp), "eval_preds": sha256_array(ep)},
        backend_mode="MONDRIAN_SPLIT_CONFORMAL",
    )

    if cp.size < 6 or ep.size < 4:
        miss = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
        return NeuroResult(
            value=MondrianConformalReport(alpha, 1.0 - alpha, miss, False, {}, miss, cp.size, ep.size),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Insufficient conformal split."),),
            provenance=prov,
        )

    if not (np.all(np.isfinite(cp)) and np.all(np.isfinite(ct)) and np.all(np.isfinite(ep)) and np.all(np.isfinite(et))):
        miss = NeuroLifted.missing(NeuroMissingReason.NON_FINITE)
        return NeuroResult(
            value=MondrianConformalReport(alpha, 1.0 - alpha, miss, False, {}, miss, cp.size, ep.size),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Non-finite conformal scores."),),
            provenance=prov,
        )

    cal_scores = np.abs(ct - cp)
    global_q = _finite_sample_conformal_quantile(cal_scores, alpha)
    group_qs: dict[str, float] = {"__GLOBAL__": global_q}

    cal_g_arr = [str(g) for g in cal_groups]
    for g in sorted(set(cal_g_arr)):
        mask_g = np.asarray([x == g for x in cal_g_arr], dtype=bool)
        if int(np.count_nonzero(mask_g)) >= 4:
            group_qs[g] = _finite_sample_conformal_quantile(cal_scores[mask_g], alpha)

    radii = np.empty(ep.size, dtype=np.float64)
    for i, g_raw in enumerate(eval_groups):
        gk = str(g_raw)
        radii[i] = group_qs[gk] if gk in group_qs else global_q

    covered = np.abs(et - ep) <= radii
    emp_cov = float(np.mean(covered))
    target_cov = 1.0 - alpha
    # Finite-sample Clopper-Pearson style 2-SE tolerance
    tol = 2.0 * math.sqrt(target_cov * alpha / max(ep.size, 1))
    within_tol = emp_cov >= (target_cov - tol)

    return NeuroResult(
        value=MondrianConformalReport(
            alpha=alpha,
            target_coverage=target_cov,
            empirical_coverage=NeuroLifted.of(emp_cov),
            calibrated_within_tolerance=within_tol,
            group_quantiles=group_qs,
            mean_interval_half_width=NeuroLifted.of(float(np.mean(radii))),
            n_calibration=int(cp.size),
            n_evaluation=int(ep.size),
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Mondrian split-conformal audit."),),
        provenance=prov,
    )


def selective_risk_abstention_curve(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    claim_id: str = "NEURO-SELECTIVE-RISK",
) -> NeuroResult[SelectiveRiskReport]:
    """Compute Brier selective-risk curve under uncertainty-ordered abstention (`|p - 0.5|`)."""
    p_arr = np.asarray(probs, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(labels, dtype=np.float64).reshape(-1)
    if p_arr.size != y_arr.size:
        raise ValueError("probs and labels must match in length.")

    prov = NeuroProvenance(
        function="enter_neuro.calibration.selective_risk_abstention_curve",
        claim_id=claim_id,
        params={"n": p_arr.size},
        input_digests={"probs": sha256_array(p_arr), "labels": sha256_array(y_arr)},
        backend_mode="SELECTIVE_ABSTENTION",
    )

    if p_arr.size < 10 or not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(y_arr))):
        reason = (
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES
            if p_arr.size < 10
            else NeuroMissingReason.NON_FINITE
        )
        miss = NeuroLifted.missing(reason)
        return NeuroResult(
            value=SelectiveRiskReport(miss, miss, miss, miss, (), ()),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Insufficient selective-risk input."),),
            provenance=prov,
        )

    confidence = np.abs(p_arr - 0.5)
    order = np.argsort(-confidence)
    losses = (p_arr[order] - y_arr[order]) ** 2

    cov_grid = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    risks: list[float] = []
    for c in cov_grid:
        k = max(1, int(round(c * p_arr.size)))
        risks.append(float(np.mean(losses[:k])))

    full_brier = risks[-1]
    sel80_brier = risks[3]
    if full_brier > 1e-15:
        rel_red = NeuroLifted.of((full_brier - sel80_brier) / full_brier)
    else:
        rel_red = NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)

    cum_risks = np.cumsum(losses) / np.arange(1, losses.size + 1, dtype=np.float64)
    aurc = float(np.mean(cum_risks))

    return NeuroResult(
        value=SelectiveRiskReport(
            full_coverage_brier=NeuroLifted.of(full_brier),
            selective_80_brier=NeuroLifted.of(sel80_brier),
            relative_risk_reduction_80=rel_red,
            aurc=NeuroLifted.of(aurc),
            coverages=cov_grid,
            risks=tuple(risks),
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Selective-risk abstention audit."),),
        provenance=prov,
    )


def grouped_oof_cv_metrics(
    X: np.ndarray,
    y_binary: np.ndarray,
    groups: Sequence[str],
    *,
    l2_penalty: float = 1.0,
    claim_id: str = "NEURO-GROUPED-OOF-CV",
) -> NeuroResult[GroupedOOFCVReport]:
    """Zero-leakage Leave-One-Group-Out (LOWO / LOTO / LODO) ridge-logistic OOF calibration."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y_binary, dtype=np.float64).reshape(-1)
    if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.size or len(groups) != y_arr.size:
        raise ValueError("X, y_binary, and groups must align.")

    g_labels = [str(g) for g in groups]
    unique_g = list(dict.fromkeys(g_labels))
    prov = NeuroProvenance(
        function="enter_neuro.calibration.grouped_oof_cv_metrics",
        claim_id=claim_id,
        params={"n_samples": y_arr.size, "n_groups": len(unique_g), "l2_penalty": l2_penalty},
        input_digests={"X": sha256_array(X_arr), "y": sha256_array(y_arr)},
        backend_mode="ZERO_LEAKAGE_LOGO_CV",
    )

    if len(unique_g) < 3 or len(set(int(v) for v in y_arr)) < 2:
        miss = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_DONORS)
        return NeuroResult(
            value=GroupedOOFCVReport(y_arr.size, len(unique_g), miss, miss, miss, miss),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Requires >=3 groups and 2 classes."),),
            provenance=prov,
        )

    oof_probs = np.empty(y_arr.size, dtype=np.float64)
    for g_hold in unique_g:
        te_mask = np.asarray([g == g_hold for g in g_labels], dtype=bool)
        tr_mask = ~te_mask
        X_tr, y_tr = X_arr[tr_mask], y_arr[tr_mask]
        X_te = X_arr[te_mask]

        # Standardize strictly inside training fold (zero leakage)
        mu = np.mean(X_tr, axis=0, keepdims=True)
        sd = np.clip(np.std(X_tr, axis=0, keepdims=True), 1e-8, None)
        Z_tr = np.column_stack([np.ones(X_tr.shape[0]), (X_tr - mu) / sd])
        Z_te = np.column_stack([np.ones(X_te.shape[0]), (X_te - mu) / sd])

        # Newton-IRLS L2-penalized logistic regression (12 steps)
        w = np.zeros(Z_tr.shape[1], dtype=np.float64)
        reg_eye = np.eye(Z_tr.shape[1], dtype=np.float64) * l2_penalty
        reg_eye[0, 0] = 1e-6
        for _ in range(12):
            logits = np.clip(Z_tr @ w, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            wt = np.clip(p * (1.0 - p), 1e-6, None)
            grad = Z_tr.T @ (p - y_tr) + reg_eye @ w
            hess = (Z_tr.T * wt) @ Z_tr + reg_eye
            step = np.linalg.solve(hess, grad)
            w = w - step
            if float(np.max(np.abs(step))) < 1e-6:
                break

        te_logits = np.clip(Z_te @ w, -20.0, 20.0)
        oof_probs[te_mask] = 1.0 / (1.0 + np.exp(-te_logits))

    brier = float(np.mean((oof_probs - y_arr) ** 2))
    pos = oof_probs[y_arr == 1.0]
    neg = oof_probs[y_arr == 0.0]
    u_stat = float(stats.mannwhitneyu(pos, neg, alternative="greater").statistic)
    auroc = u_stat / float(pos.size * neg.size)

    # 10-bin Expected Calibration Error (ECE)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b_idx in range(10):
        if b_idx < 9:
            in_bin = (oof_probs >= bins[b_idx]) & (oof_probs < bins[b_idx + 1])
        else:
            in_bin = (oof_probs >= bins[b_idx]) & (oof_probs <= bins[b_idx + 1])
        cnt = int(np.count_nonzero(in_bin))
        if cnt > 0:
            ece += (cnt / float(y_arr.size)) * abs(
                float(np.mean(oof_probs[in_bin]) - np.mean(y_arr[in_bin]))
            )

    q90 = _finite_sample_conformal_quantile(np.abs(y_arr - oof_probs), 0.10)

    return NeuroResult(
        value=GroupedOOFCVReport(
            n_samples=int(y_arr.size),
            n_groups=len(unique_g),
            auroc=NeuroLifted.of(auroc),
            brier_score=NeuroLifted.of(brier),
            ece_10bin=NeuroLifted.of(ece),
            conformal_q90=NeuroLifted.of(q90),
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Zero-leakage grouped OOF CV."),),
        provenance=prov,
    )
