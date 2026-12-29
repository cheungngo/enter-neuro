"""EN-ALG-41, 42, 44, 45, 47, 48: Neural Network Resilience and Structural Repair."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from enter_neuro._version import BAR_INCREMENT


@dataclass(frozen=True)
class CueMarginCertificateResult:
    """EN-ALG-41 (Psy01-A): Classifier logit margin and Lipschitz robustness radius."""

    clean_accuracy: float
    mean_correct_margin: float
    median_certified_radius: float
    q10_certified_radius: float
    lipschitz_constant: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-41",
            "clean_accuracy": self.clean_accuracy,
            "mean_correct_margin": self.mean_correct_margin,
            "median_certified_radius": self.median_certified_radius,
            "q10_certified_radius": self.q10_certified_radius,
            "lipschitz_constant": self.lipschitz_constant,
            "bar_increment": self.bar_increment,
        }


def cue_margin_certificate(
    logits: np.ndarray,
    true_labels: np.ndarray,
    *,
    lipschitz_constant: float,
) -> CueMarginCertificateResult:
    """EN-ALG-41 (Psy01-A): Certified perturbation radius m(x) / (2 L) when m(x) > 0."""
    L_mat = np.asarray(logits, dtype=float)
    y = np.asarray(true_labels, dtype=int).reshape(-1)
    if L_mat.ndim != 2 or L_mat.shape[0] != y.size or L_mat.shape[1] < 2 or y.size == 0:
        raise ValueError("logits [N, C >= 2] and true_labels [N] must align")
    if not np.isfinite(L_mat).all() or not math.isfinite(lipschitz_constant) or lipschitz_constant <= 0.0:
        raise ValueError("Logits must be finite and lipschitz_constant > 0")

    n, c = L_mat.shape
    if np.any(y < 0) or np.any(y >= c):
        raise ValueError("true_labels out of class range")

    margins = np.empty(n, dtype=float)
    for i in range(n):
        yi = int(y[i])
        other = np.delete(L_mat[i], yi)
        margins[i] = float(L_mat[i, yi] - np.max(other))

    radii = np.maximum(0.0, margins) / (2.0 * lipschitz_constant)
    acc = float(np.mean(margins > 0.0))

    return CueMarginCertificateResult(
        clean_accuracy=acc,
        mean_correct_margin=float(np.mean(margins)),
        median_certified_radius=float(np.median(radii)),
        q10_certified_radius=float(np.quantile(radii, 0.10)),
        lipschitz_constant=float(lipschitz_constant),
    )


@dataclass(frozen=True)
class PruningScheduleEquivalenceResult:
    """EN-ALG-42 (Psy01-A): Fixed-weight phased vs one-shot magnitude pruning equivalence."""

    retained_count_phased: int
    retained_count_oneshot: int
    hamming_mask_disagreement: int
    masks_identical: bool
    tie_at_boundary_detected: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-42",
            "retained_count_phased": self.retained_count_phased,
            "retained_count_oneshot": self.retained_count_oneshot,
            "hamming_mask_disagreement": self.hamming_mask_disagreement,
            "masks_identical": self.masks_identical,
            "tie_at_boundary_detected": self.tie_at_boundary_detected,
            "bar_increment": self.bar_increment,
        }


def pruning_schedule_equivalence(
    weights: np.ndarray,
    phased_retention_counts: Sequence[int],
) -> PruningScheduleEquivalenceResult:
    """EN-ALG-42 (Psy01-A): Verify fixed-weight deterministic phased magnitude pruning == one-shot."""
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size == 0 or not np.isfinite(w).all() or not phased_retention_counts:
        raise ValueError("weights must be finite non-empty and phased_retention_counts non-empty")

    counts = [int(k) for k in phased_retention_counts]
    if any(k < 0 or k > w.size for k in counts) or any(
        counts[i + 1] > counts[i] for i in range(len(counts) - 1)
    ):
        raise ValueError("phased_retention_counts must be non-increasing integers in [0, N]")

    abs_w = np.abs(w)
    # Deterministic stable lexicographic ranking: (-|w_i|, +i)
    rank_order = np.lexsort((np.arange(w.size), -abs_w))

    # One-shot final mask
    k_final = counts[-1]
    oneshot_mask = np.zeros(w.size, dtype=bool)
    if k_final > 0:
        oneshot_mask[rank_order[:k_final]] = True

    # Phased nested pruning
    phased_mask = np.ones(w.size, dtype=bool)
    for k_step in counts:
        active_idx = np.flatnonzero(phased_mask)
        sub_order = active_idx[np.lexsort((active_idx, -abs_w[active_idx]))]
        next_mask = np.zeros(w.size, dtype=bool)
        if k_step > 0:
            next_mask[sub_order[:k_step]] = True
        phased_mask = next_mask

    disagree = int(np.count_nonzero(phased_mask != oneshot_mask))
    tie_detected = False
    if 0 < k_final < w.size:
        tie_detected = bool(abs(abs_w[rank_order[k_final - 1]] - abs_w[rank_order[k_final]]) <= 1e-15)

    return PruningScheduleEquivalenceResult(
        retained_count_phased=int(np.count_nonzero(phased_mask)),
        retained_count_oneshot=int(np.count_nonzero(oneshot_mask)),
        hamming_mask_disagreement=disagree,
        masks_identical=(disagree == 0),
        tie_at_boundary_detected=tie_detected,
    )


@dataclass(frozen=True)
class StructuralMemoryIndexResult:
    """EN-ALG-44 (Psy03-B): Cumulative removal S_t and persistent removal P_{a,b}."""

    cumulative_removal_by_step: tuple[float, ...]
    persistent_removal_fraction: float
    transiently_restored_fraction: float
    window_a: int
    window_b: int
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-44",
            "cumulative_removal_by_step": list(self.cumulative_removal_by_step),
            "persistent_removal_fraction": self.persistent_removal_fraction,
            "transiently_restored_fraction": self.transiently_restored_fraction,
            "window_a": self.window_a,
            "window_b": self.window_b,
            "bar_increment": self.bar_increment,
        }


def structural_memory_index(
    binary_masks_over_time: np.ndarray,
    *,
    window_a: int = 1,
    window_b: int | None = None,
) -> StructuralMemoryIndexResult:
    """EN-ALG-44 (Psy03-B): Track structural mask removal S_t and persistence P_{a,b}."""
    M = np.asarray(binary_masks_over_time, dtype=bool)
    if M.ndim != 2 or M.shape[0] < 2:
        raise ValueError("binary_masks_over_time must have shape [T >= 2, N_params]")
    t_steps = M.shape[0]
    wb = (t_steps - 1) if window_b is None else int(window_b)
    if not (0 <= window_a <= wb < t_steps):
        raise ValueError("Invalid persistence interval [window_a, window_b]")

    m0 = M[0]
    n0 = int(np.count_nonzero(m0))
    if n0 == 0:
        raise ValueError("Initial mask M_0 must have positive active support ||M_0||_0 > 0")

    s_t = tuple(float(1.0 - (np.count_nonzero(M[t]) / float(n0))) for t in range(t_steps))
    ever_removed = m0 & (~np.all(M[window_a : wb + 1], axis=0))
    persist_removed = m0 & np.all(~M[window_a : wb + 1], axis=0)

    p_ab = float(np.count_nonzero(persist_removed) / float(n0))
    trans = float((np.count_nonzero(ever_removed) - np.count_nonzero(persist_removed)) / float(n0))

    return StructuralMemoryIndexResult(
        cumulative_removal_by_step=s_t,
        persistent_removal_fraction=p_ab,
        transiently_restored_fraction=trans,
        window_a=window_a,
        window_b=wb,
    )


@dataclass(frozen=True)
class RepairBudgetOptimizerResult:
    """EN-ALG-45 (Psy03-A/B): Held-out evaluation of budgeted mask restoration policies."""

    budget: float
    restored_indices_magnitude: tuple[int, ...]
    restored_indices_gradient: tuple[int, ...]
    heldout_loss_damaged: float
    heldout_loss_random: float
    heldout_loss_magnitude: float
    heldout_loss_gradient: float
    best_policy: str
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-45",
            "budget": self.budget,
            "restored_indices_magnitude": list(self.restored_indices_magnitude),
            "restored_indices_gradient": list(self.restored_indices_gradient),
            "heldout_loss_damaged": self.heldout_loss_damaged,
            "heldout_loss_random": self.heldout_loss_random,
            "heldout_loss_magnitude": self.heldout_loss_magnitude,
            "heldout_loss_gradient": self.heldout_loss_gradient,
            "best_policy": self.best_policy,
            "bar_increment": self.bar_increment,
        }


def repair_budget_optimizer(
    original_weights: np.ndarray,
    damaged_mask: np.ndarray,
    costs: np.ndarray,
    *,
    budget: float,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    rng_seed: int = 20261229,
) -> RepairBudgetOptimizerResult:
    """EN-ALG-45 (Psy03-A/B): Select repair indices strictly on (X_dev, y_dev); score on (X_eval, y_eval)."""
    w_orig = np.asarray(original_weights, dtype=float).reshape(-1)
    m_dam = np.asarray(damaged_mask, dtype=bool).reshape(-1)
    c_arr = np.asarray(costs, dtype=float).reshape(-1)
    Xd = np.asarray(X_dev, dtype=float)
    yd = np.asarray(y_dev, dtype=float).reshape(-1)
    Xe = np.asarray(X_eval, dtype=float)
    ye = np.asarray(y_eval, dtype=float).reshape(-1)

    p = w_orig.size
    if m_dam.size != p or c_arr.size != p or Xd.shape[1] != p or Xe.shape[1] != p:
        raise ValueError("Weight, mask, cost, and feature dimensions must match")
    if np.any(c_arr <= 0.0) or budget < 0.0:
        raise ValueError("Costs must be positive and budget >= 0")

    removed = np.flatnonzero(~m_dam)

    def _eval_loss(mask_vec: np.ndarray) -> float:
        w_eff = np.where(mask_vec, w_orig, 0.0)
        return float(np.mean((ye - (Xe @ w_eff)) ** 2))

    def _knapsack_greedy(scores_by_idx: dict[int, float]) -> tuple[int, ...]:
        ordered = sorted(removed.tolist(), key=lambda i: (-scores_by_idx[i] / float(c_arr[i]), i))
        chosen: list[int] = []
        spent = 0.0
        for idx in ordered:
            if spent + float(c_arr[idx]) <= budget + 1e-12:
                chosen.append(idx)
                spent += float(c_arr[idx])
        return tuple(sorted(chosen))

    # 1. Magnitude policy
    mag_scores = {int(i): abs(float(w_orig[i])) for i in removed}
    mag_sel = _knapsack_greedy(mag_scores)

    # 2. Development-set gradient alignment policy (zero access to y_eval!)
    w_dam = np.where(m_dam, w_orig, 0.0)
    resid_dev = yd - (Xd @ w_dam)
    grad_dev = (-2.0 / float(max(yd.size, 1))) * (Xd.T @ resid_dev)
    # Expected 1st-order loss reduction when restoring w_orig[i]: -grad_dev[i] * w_orig[i]
    grad_scores = {int(i): max(0.0, float(-grad_dev[i] * w_orig[i])) for i in removed}
    grad_sel = _knapsack_greedy(grad_scores)

    # 3. Random policy baseline
    rng = np.random.default_rng(rng_seed)
    rand_scores = {int(i): float(rng.uniform(0.0, 1.0)) for i in removed}
    rand_sel = _knapsack_greedy(rand_scores)

    loss_dam = _eval_loss(m_dam)
    m_mag = m_dam.copy()
    m_mag[list(mag_sel)] = True
    loss_mag = _eval_loss(m_mag)

    m_grd = m_dam.copy()
    m_grd[list(grad_sel)] = True
    loss_grd = _eval_loss(m_grd)

    m_rnd = m_dam.copy()
    m_rnd[list(rand_sel)] = True
    loss_rnd = _eval_loss(m_rnd)

    best = min(
        [("gradient_ranked", loss_grd), ("magnitude_ranked", loss_mag), ("random", loss_rnd)],
        key=lambda kv: kv[1],
    )[0]

    return RepairBudgetOptimizerResult(
        budget=float(budget),
        restored_indices_magnitude=mag_sel,
        restored_indices_gradient=grad_sel,
        heldout_loss_damaged=loss_dam,
        heldout_loss_random=loss_rnd,
        heldout_loss_magnitude=loss_mag,
        heldout_loss_gradient=loss_grd,
        best_policy=best,
    )


@dataclass(frozen=True)
class ProbeAttributionDecompositionResult:
    """EN-ALG-47 (Psy03-C): Difference-in-differences probe sensitivity diagnostic."""

    did_interaction_d: float
    model1_probe_delta: float
    model0_probe_delta: float
    baseline_model_shift: float
    causal_attribution_certified: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-47",
            "did_interaction_d": self.did_interaction_d,
            "model1_probe_delta": self.model1_probe_delta,
            "model0_probe_delta": self.model0_probe_delta,
            "baseline_model_shift": self.baseline_model_shift,
            "causal_attribution_certified": self.causal_attribution_certified,
            "bar_increment": self.bar_increment,
        }


def probe_attribution_decomposition(
    *,
    a_m0_p0: float,
    a_m0_p1: float,
    a_m1_p0: float,
    a_m1_p1: float,
) -> ProbeAttributionDecompositionResult:
    """EN-ALG-47 (Psy03-C): Compute D = [A(M1,P1) - A(M1,P0)] - [A(M0,P1) - A(M0,P0)]."""
    if not all(math.isfinite(v) for v in (a_m0_p0, a_m0_p1, a_m1_p0, a_m1_p1)):
        raise ValueError("All four model-probe performance values must be finite")
    d1 = float(a_m1_p1 - a_m1_p0)
    d0 = float(a_m0_p1 - a_m0_p0)
    return ProbeAttributionDecompositionResult(
        did_interaction_d=float(d1 - d0),
        model1_probe_delta=d1,
        model0_probe_delta=d0,
        baseline_model_shift=float(a_m1_p0 - a_m0_p0),
        causal_attribution_certified=False,
    )


@dataclass(frozen=True)
class EqualPerformanceStressGapResult:
    """EN-ALG-48 (Psy01-A): Integrated stress divergence between clean-matched models."""

    clean_gap_at_zero: float
    clean_equivalence_satisfied: bool
    integrated_stress_gap: float
    normalized_mean_stress_gap: float
    max_pointwise_stress_gap: float
    more_robust_model: str
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-48",
            "clean_gap_at_zero": self.clean_gap_at_zero,
            "clean_equivalence_satisfied": self.clean_equivalence_satisfied,
            "integrated_stress_gap": self.integrated_stress_gap,
            "normalized_mean_stress_gap": self.normalized_mean_stress_gap,
            "max_pointwise_stress_gap": self.max_pointwise_stress_gap,
            "more_robust_model": self.more_robust_model,
            "bar_increment": self.bar_increment,
        }


def equal_performance_stress_gap(
    stress_levels: np.ndarray,
    scores_model_1: np.ndarray,
    scores_model_2: np.ndarray,
    *,
    clean_tolerance_eps: float = 0.02,
) -> EqualPerformanceStressGapResult:
    """EN-ALG-48 (Psy01-A): Trapezoidal stress gap int_0^{s_max} |A_1(s) - A_2(s)| ds."""
    s = np.asarray(stress_levels, dtype=float).reshape(-1)
    a1 = np.asarray(scores_model_1, dtype=float).reshape(-1)
    a2 = np.asarray(scores_model_2, dtype=float).reshape(-1)
    if s.size < 2 or a1.size != s.size or a2.size != s.size:
        raise ValueError("stress_levels, scores_model_1, and scores_model_2 must align with len >= 2")
    if not (np.isfinite(s).all() and np.isfinite(a1).all() and np.isfinite(a2).all()):
        raise ValueError("Non-finite stress curve values")

    order = np.argsort(s)
    so, y1, y2 = s[order], a1[order], a2[order]
    if so[0] < 0.0 or float(so[-1] - so[0]) <= 0.0:
        raise ValueError("stress_levels must be non-negative with positive span")

    clean_gap = abs(float(y1[0] - y2[0]))
    abs_diff = np.abs(y1 - y2)
    # Trapezoidal integration compatible with NumPy 1.x and 2.x
    ds = so[1:] - so[:-1]
    integral = float(np.sum(0.5 * (abs_diff[:-1] + abs_diff[1:]) * ds))
    span = float(so[-1] - so[0])
    auc1 = float(np.sum(0.5 * (y1[:-1] + y1[1:]) * ds))
    auc2 = float(np.sum(0.5 * (y2[:-1] + y2[1:]) * ds))
    winner = "model_1" if auc1 > auc2 + 1e-12 else ("model_2" if auc2 > auc1 + 1e-12 else "tie")

    return EqualPerformanceStressGapResult(
        clean_gap_at_zero=clean_gap,
        clean_equivalence_satisfied=(clean_gap <= clean_tolerance_eps),
        integrated_stress_gap=integral,
        normalized_mean_stress_gap=integral / span,
        max_pointwise_stress_gap=float(np.max(abs_diff)),
        more_robust_model=winner,
    )
