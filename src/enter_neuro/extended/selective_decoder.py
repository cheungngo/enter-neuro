"""EN-ALG-78 (AASD): Ambiguity-Aware Selective Decoder with independent calibration abstention."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from enter_neuro._version import BAR_INCREMENT


@dataclass(frozen=True)
class AmbiguityAwareSelectiveDecoderResult:
    """EN-ALG-78 (AASD): Multi-axis uncertainty U(x) = sum_j w_j u_j(x) selective prediction."""

    learned_weights: tuple[float, ...]
    threshold_tau: float
    target_min_coverage: float
    heldout_coverage: float
    heldout_full_risk: float
    heldout_selective_risk: float
    abstained_count: int
    decisions: tuple[str, ...]
    conformal_coverage_certified: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-78",
            "learned_weights": list(self.learned_weights),
            "threshold_tau": self.threshold_tau,
            "target_min_coverage": self.target_min_coverage,
            "heldout_coverage": self.heldout_coverage,
            "heldout_full_risk": self.heldout_full_risk,
            "heldout_selective_risk": self.heldout_selective_risk,
            "abstained_count": self.abstained_count,
            "conformal_coverage_certified": self.conformal_coverage_certified,
            "bar_increment": self.bar_increment,
        }


def ambiguity_aware_selective_decoder(
    cal_uncertainty_features: np.ndarray,
    cal_losses: np.ndarray,
    eval_uncertainty_features: np.ndarray,
    eval_losses: np.ndarray,
    eval_predictions: np.ndarray,
    *,
    target_min_coverage: float = 0.75,
) -> AmbiguityAwareSelectiveDecoderResult:
    """EN-ALG-78 (AASD): Fit nonnegative uncertainty weights & tau on calibration split; apply to eval."""
    Uc = np.asarray(cal_uncertainty_features, dtype=float)
    lc = np.asarray(cal_losses, dtype=float).reshape(-1)
    Ue = np.asarray(eval_uncertainty_features, dtype=float)
    le = np.asarray(eval_losses, dtype=float).reshape(-1)
    pe = np.asarray(eval_predictions).reshape(-1)

    if Uc.ndim != 2 or Ue.ndim != 2 or Uc.shape[1] != Ue.shape[1]:
        raise ValueError("Calibration and eval uncertainty feature matrices must share [*, K]")
    if Uc.shape[0] != lc.size or Ue.shape[0] != le.size or pe.size != le.size or lc.size < 6 or le.size < 4:
        raise ValueError("Uncertainty feature rows must match loss/prediction lengths")
    if not (0.0 < target_min_coverage <= 1.0):
        raise ValueError("target_min_coverage must lie in (0, 1]")
    if not (np.isfinite(Uc).all() and np.isfinite(lc).all() and np.isfinite(Ue).all() and np.isfinite(le).all()):
        raise ValueError("Non-finite uncertainty or loss inputs")

    # Standardize uncertainty features using strictly calibration statistics
    mu = np.mean(Uc, axis=0, keepdims=True)
    sd = np.where(np.std(Uc, axis=0, keepdims=True) > 1e-10, np.std(Uc, axis=0, keepdims=True), 1.0)
    Zc = (Uc - mu) / sd
    Ze = (Ue - mu) / sd

    # Nonnegative correlation alignment weights predicting calibration loss
    lc_c = lc - float(np.mean(lc))
    raw_w = np.maximum(0.0, Zc.T @ lc_c)
    if float(np.sum(raw_w)) <= 1e-12:
        w = np.full(Uc.shape[1], 1.0 / float(Uc.shape[1]), dtype=float)
    else:
        w = raw_w / float(np.sum(raw_w))

    u_cal = Zc @ w
    tau = float(np.quantile(u_cal, target_min_coverage))

    u_eval = Ze @ w
    accept = u_eval <= tau + 1e-12
    cov = float(np.mean(accept))
    full_risk = float(np.mean(le))
    sel_risk = float(np.mean(le[accept])) if np.any(accept) else full_risk
    decisions = tuple(str(pe[i]) if bool(accept[i]) else "ABSTAIN" for i in range(pe.size))

    return AmbiguityAwareSelectiveDecoderResult(
        learned_weights=tuple(float(x) for x in w),
        threshold_tau=tau,
        target_min_coverage=float(target_min_coverage),
        heldout_coverage=cov,
        heldout_full_risk=full_risk,
        heldout_selective_risk=sel_risk,
        abstained_count=int(np.count_nonzero(~accept)),
        decisions=decisions,
        conformal_coverage_certified=False,
    )
