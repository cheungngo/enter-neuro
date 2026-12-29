"""EN-ALG-25..32: Observability and Identifiability family."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from enter_neuro._version import BAR_INCREMENT
from enter_neuro.extended.contracts import (
    EvidenceDimensionStatus,
    ProvenanceClass,
    build_extended_result_envelope,
)
from enter_neuro.extended.fibre_resolution import (
    MinimalObservableSupplyResult,
    minimal_observable_supply,
)


@dataclass(frozen=True)
class NullspaceAudit:
    """EN-ALG-26 (Fibre-Res-A) result matching Section 15.1 contract."""

    observation_rank: int
    nullity: int
    absolute_defect: float
    relative_defect: float
    tolerance: float
    numerically_resolved: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-26",
            "observation_rank": self.observation_rank,
            "nullity": self.nullity,
            "absolute_defect": self.absolute_defect,
            "relative_defect": self.relative_defect,
            "tolerance": self.tolerance,
            "numerically_resolved": self.numerically_resolved,
            "bar_increment": self.bar_increment,
        }

    def to_envelope(self) -> dict[str, Any]:
        return build_extended_result_envelope(
            algorithm_id="EN-ALG-26",
            results=self.to_dict(),
            assumptions=("linear_observation_y_eq_Ax", "linear_target_t_eq_Bx"),
            limitations=("numerical_svd_rank_diagnostic_not_exact_symbolic_proof",),
            provenance_class=ProvenanceClass.DOCUMENTARY_TRANSFER,
            documentary_sources=("Fibre-Res-A",),
            identifiability_status=(
                EvidenceDimensionStatus.PASSED_DECLARED_TEST
                if self.numerically_resolved
                else EvidenceDimensionStatus.FAILED
            ),
        )


def joint_nullspace_defect(
    A: np.ndarray,
    B: np.ndarray,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> NullspaceAudit:
    """EN-ALG-26 (Fibre-Res-A): Evaluate target visibility ||B P_{ker A}||_2."""
    A_mat = np.asarray(A, dtype=float)
    B_mat = np.asarray(B, dtype=float)
    if A_mat.ndim != 2 or B_mat.ndim != 2:
        raise ValueError("A and B must be matrices")
    if A_mat.shape[1] != B_mat.shape[1]:
        raise ValueError("Incompatible state dimensions")
    if min(A_mat.shape) == 0 or min(B_mat.shape) == 0:
        raise ValueError("Empty matrices are unsupported")
    if not np.isfinite(A_mat).all() or not np.isfinite(B_mat).all():
        raise ValueError("Non-finite matrix entries")
    if not np.isfinite(rtol) or not np.isfinite(atol) or rtol < 0.0 or atol < 0.0:
        raise ValueError("Invalid tolerances")

    _, singular_values, vh = np.linalg.svd(A_mat, full_matrices=True)
    cutoff = max(atol, rtol * float(singular_values[0]))
    rank = int(np.count_nonzero(singular_values > cutoff))
    null_basis = vh[rank:].T

    if null_basis.shape[1] == 0:
        defect = 0.0
    else:
        defect = float(np.linalg.norm(B_mat @ null_basis, ord=2))

    target_norm = float(np.linalg.norm(B_mat, ord=2))
    relative = (defect / target_norm) if target_norm > 0.0 else 0.0
    tolerance = atol + rtol * target_norm

    return NullspaceAudit(
        observation_rank=rank,
        nullity=int(A_mat.shape[1] - rank),
        absolute_defect=defect,
        relative_defect=relative,
        tolerance=tolerance,
        numerically_resolved=bool(defect <= tolerance),
    )


@dataclass(frozen=True)
class ConditionalFibreRefinementResult:
    """EN-ALG-27 (Big-Obs-Fibre-A): Cross-fitted risk reduction Delta R = R(Z) - R(Z, W)."""

    baseline_risk_z: float
    refined_risk_zw: float
    delta_risk: float
    ci95_lower: float
    ci95_upper: float
    n_folds: int
    refinement_positive: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-27",
            "baseline_risk_z": self.baseline_risk_z,
            "refined_risk_zw": self.refined_risk_zw,
            "delta_risk": self.delta_risk,
            "ci95_lower": self.ci95_lower,
            "ci95_upper": self.ci95_upper,
            "n_folds": self.n_folds,
            "refinement_positive": self.refinement_positive,
            "bar_increment": self.bar_increment,
        }


def conditional_fibre_refinement(
    Z: np.ndarray,
    W: np.ndarray,
    Y: np.ndarray,
    *,
    groups: Sequence[str] | None = None,
    n_folds: int = 5,
    ridge_alpha: float = 1e-2,
) -> ConditionalFibreRefinementResult:
    """EN-ALG-27 (Big-Obs-Fibre-A): Out-of-fold cross-fitted conditional risk reduction."""
    Z_mat = np.asarray(Z, dtype=float)
    if Z_mat.ndim == 1:
        Z_mat = Z_mat.reshape(-1, 1)
    W_mat = np.asarray(W, dtype=float)
    if W_mat.ndim == 1:
        W_mat = W_mat.reshape(-1, 1)
    Y_mat = np.asarray(Y, dtype=float)
    if Y_mat.ndim == 1:
        Y_mat = Y_mat.reshape(-1, 1)

    n = Z_mat.shape[0]
    if W_mat.shape[0] != n or Y_mat.shape[0] != n or n < max(8, 2 * n_folds):
        raise ValueError("Z, W, Y must align with sufficient observations for cross-fitting")
    if not (np.isfinite(Z_mat).all() and np.isfinite(W_mat).all() and np.isfinite(Y_mat).all()):
        raise ValueError("Non-finite inputs in conditional_fibre_refinement")

    if groups is not None:
        if len(groups) != n:
            raise ValueError("groups length must equal n")
        uniq = list(dict.fromkeys(str(g) for g in groups))
        eff_folds = min(n_folds, len(uniq))
        if eff_folds < 2:
            raise ValueError("Require >= 2 distinct groups for cross-fitting")
        g_to_fold = {g: idx % eff_folds for idx, g in enumerate(uniq)}
        fold_ids = np.asarray([g_to_fold[str(g)] for g in groups], dtype=int)
    else:
        eff_folds = n_folds
        fold_ids = np.arange(n, dtype=int) % eff_folds

    ZW_mat = np.hstack([Z_mat, W_mat])
    err_z = np.empty(n, dtype=float)
    err_zw = np.empty(n, dtype=float)

    def _ridge_predict(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = np.where(X_tr.std(axis=0, keepdims=True) > 1e-10, X_tr.std(axis=0, keepdims=True), 1.0)
        D_tr = np.hstack([np.ones((X_tr.shape[0], 1)), (X_tr - mu) / sd])
        D_te = np.hstack([np.ones((X_te.shape[0], 1)), (X_te - mu) / sd])
        reg = ridge_alpha * np.eye(D_tr.shape[1])
        reg[0, 0] = 0.0
        coef = np.linalg.solve(D_tr.T @ D_tr + reg, D_tr.T @ Y_tr)
        return D_te @ coef

    for f in range(eff_folds):
        te = fold_ids == f
        tr = ~te
        pred_z = _ridge_predict(Z_mat[tr], Y_mat[tr], Z_mat[te])
        pred_zw = _ridge_predict(ZW_mat[tr], Y_mat[tr], ZW_mat[te])
        err_z[te] = np.sum((Y_mat[te] - pred_z) ** 2, axis=1)
        err_zw[te] = np.sum((Y_mat[te] - pred_zw) ** 2, axis=1)

    diffs = err_z - err_zw
    r_z = float(np.mean(err_z))
    r_zw = float(np.mean(err_zw))
    delta = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / math.sqrt(n))

    return ConditionalFibreRefinementResult(
        baseline_risk_z=r_z,
        refined_risk_zw=r_zw,
        delta_risk=delta,
        ci95_lower=delta - 1.96 * se,
        ci95_upper=delta + 1.96 * se,
        n_folds=eff_folds,
        refinement_positive=bool(delta - 1.96 * se > 0.0),
    )


@dataclass(frozen=True)
class HiddenRuleBayesCeilingResult:
    """EN-ALG-28 (Psy03-D): Discrete Bayes optimal accuracy A*(Z) and irreducible error R*(Z)."""

    bayes_optimal_accuracy: float
    irreducible_bayes_error: float
    observed_decoder_accuracy: float | None
    underfitting_gap: float | None
    n_distinct_cells: int
    dominant_limitation: str
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-28",
            "bayes_optimal_accuracy": self.bayes_optimal_accuracy,
            "irreducible_bayes_error": self.irreducible_bayes_error,
            "observed_decoder_accuracy": self.observed_decoder_accuracy,
            "underfitting_gap": self.underfitting_gap,
            "n_distinct_cells": self.n_distinct_cells,
            "dominant_limitation": self.dominant_limitation,
            "bar_increment": self.bar_increment,
        }


def hidden_rule_bayes_ceiling(
    discrete_observations: np.ndarray,
    discrete_labels: np.ndarray,
    *,
    observed_decoder_accuracy: float | None = None,
) -> HiddenRuleBayesCeilingResult:
    """EN-ALG-28 (Psy03-D): Estimate A*(Z) = E_Z[max_y P(Y=y|Z)] over discrete/quantized cells."""
    Z = np.asarray(discrete_observations)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    Y = np.asarray(discrete_labels).reshape(-1)
    n = Y.size
    if Z.shape[0] != n or n < 4:
        raise ValueError("discrete_observations and discrete_labels must align with n >= 4")

    cells: dict[tuple[Any, ...], dict[Any, int]] = {}
    for i in range(n):
        key = tuple(Z[i].tolist())
        lbl = Y[i].item() if hasattr(Y[i], "item") else Y[i]
        if key not in cells:
            cells[key] = {}
        if lbl not in cells[key]:
            cells[key][lbl] = 0
        cells[key][lbl] += 1

    max_correct = sum(max(counts.values()) for counts in cells.values())
    a_star = float(max_correct / float(n))
    r_star = 1.0 - a_star

    gap: float | None = None
    if observed_decoder_accuracy is not None:
        if not math.isfinite(observed_decoder_accuracy):
            raise ValueError("observed_decoder_accuracy must be finite")
        gap = a_star - float(observed_decoder_accuracy)

    if r_star >= 0.15 and (gap is None or gap <= 0.05):
        dom = "OBSERVATIONALLY_UNDERDETERMINED_HIDDEN_RULE"
    elif gap is not None and gap > 0.10:
        dom = "DECODER_UNDERFITTING_BELOW_BAYES_CEILING"
    else:
        dom = "NEAR_SATURATED_OBSERVABLE_TASK"

    return HiddenRuleBayesCeilingResult(
        bayes_optimal_accuracy=a_star,
        irreducible_bayes_error=r_star,
        observed_decoder_accuracy=observed_decoder_accuracy,
        underfitting_gap=gap,
        n_distinct_cells=len(cells),
        dominant_limitation=dom,
    )


@dataclass(frozen=True)
class EquivalencePartitionResult:
    """EN-ALG-29 (En03-A): Exact transitive observational equivalence classes."""

    n_samples: int
    n_classes: int
    max_class_cardinality: int
    mean_within_class_variance: float
    mean_within_class_entropy_bits: float
    ambiguous_class_count: int
    pure_partition: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-29",
            "n_samples": self.n_samples,
            "n_classes": self.n_classes,
            "max_class_cardinality": self.max_class_cardinality,
            "mean_within_class_variance": self.mean_within_class_variance,
            "mean_within_class_entropy_bits": self.mean_within_class_entropy_bits,
            "ambiguous_class_count": self.ambiguous_class_count,
            "pure_partition": self.pure_partition,
            "bar_increment": self.bar_increment,
        }


def observational_equivalence_partition(
    observations: np.ndarray,
    targets: np.ndarray,
    *,
    quantization_step: float | None = None,
) -> EquivalencePartitionResult:
    """EN-ALG-29 (En03-A): Partition states by transitive O(x_i) == O(x_j) (or grid quantization)."""
    obs = np.asarray(observations)
    if obs.ndim == 1:
        obs = obs.reshape(-1, 1)
    tgt = np.asarray(targets, dtype=float).reshape(-1)
    n = tgt.size
    if obs.shape[0] != n or n == 0 or not np.isfinite(tgt).all():
        raise ValueError("Invalid observations or targets")

    if quantization_step is not None:
        if not math.isfinite(quantization_step) or quantization_step <= 0.0:
            raise ValueError("quantization_step must be finite and positive")
        obs_f = np.asarray(obs, dtype=float)
        if not np.isfinite(obs_f).all():
            raise ValueError("Non-finite observations")
        keys_arr = np.floor(obs_f / quantization_step + 0.5).astype(np.int64)
    else:
        keys_arr = obs

    buckets: dict[tuple[Any, ...], list[float]] = {}
    for i in range(n):
        k = tuple(keys_arr[i].tolist())
        if k not in buckets:
            buckets[k] = []
        buckets[k].append(float(tgt[i]))

    weighted_var = 0.0
    weighted_ent = 0.0
    ambig = 0
    max_card = 0
    for vals in buckets.values():
        m = len(vals)
        if m > max_card:
            max_card = m
        v_arr = np.asarray(vals, dtype=float)
        var_c = float(np.var(v_arr))
        _, cnts = np.unique(np.round(v_arr, 8), return_counts=True)
        probs = cnts / float(m)
        ent_c = -float(np.sum(probs * np.log2(probs)))
        if cnts.size > 1:
            ambig += 1
        weighted_var += (m / float(n)) * var_c
        weighted_ent += (m / float(n)) * ent_c

    return EquivalencePartitionResult(
        n_samples=n,
        n_classes=len(buckets),
        max_class_cardinality=max_card,
        mean_within_class_variance=weighted_var,
        mean_within_class_entropy_bits=weighted_ent,
        ambiguous_class_count=ambig,
        pure_partition=(ambig == 0),
    )


@dataclass(frozen=True)
class HypercubeAffinityRiskResult:
    """EN-ALG-30 (Math02-C): Assouad hypercube neighboring affinities and Hamming risk lower bound."""

    dimension_d: int
    coordinate_affinities: tuple[float, ...]
    hamming_risk_lower_bound: float
    normalized_per_bit_risk_floor: float
    single_shot_separable: bool
    estimator_uncertainty_se: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-30",
            "dimension_d": self.dimension_d,
            "coordinate_affinities": list(self.coordinate_affinities),
            "hamming_risk_lower_bound": self.hamming_risk_lower_bound,
            "normalized_per_bit_risk_floor": self.normalized_per_bit_risk_floor,
            "single_shot_separable": self.single_shot_separable,
            "estimator_uncertainty_se": self.estimator_uncertainty_se,
            "bar_increment": self.bar_increment,
        }


def hypercube_affinity_risk_audit(
    neighbor_histograms_minus: Sequence[np.ndarray],
    neighbor_histograms_plus: Sequence[np.ndarray],
) -> HypercubeAffinityRiskResult:
    """EN-ALG-30 (Math02-C): Compute Aff(P_v, P_{v^(j)}) = 1 - TV and Assouad Hamming risk bound."""
    d = len(neighbor_histograms_minus)
    if d == 0 or len(neighbor_histograms_plus) != d:
        raise ValueError("Provide matching non-empty neighbor histogram lists across d coordinates")

    affs: list[float] = []
    var_sum = 0.0
    for j in range(d):
        h0 = np.asarray(neighbor_histograms_minus[j], dtype=float).reshape(-1)
        h1 = np.asarray(neighbor_histograms_plus[j], dtype=float).reshape(-1)
        if h0.size != h1.size or h0.size < 2:
            raise ValueError("Neighbor histograms must share bin count >= 2")
        if np.any(h0 < 0.0) or np.any(h1 < 0.0) or float(h0.sum()) <= 0.0 or float(h1.sum()) <= 0.0:
            raise ValueError("Histograms must be nonnegative with positive mass")
        n_eff = min(float(h0.sum()), float(h1.sum()))
        p0 = h0 / float(h0.sum())
        p1 = h1 / float(h1.sum())
        tv = 0.5 * float(np.sum(np.abs(p0 - p1)))
        aff = max(0.0, min(1.0, 1.0 - tv))
        affs.append(aff)
        var_sum += 0.25 / max(n_eff, 1.0)

    hamming_lb = 0.5 * float(sum(affs))
    per_bit = hamming_lb / float(d)
    se = 0.5 * math.sqrt(var_sum)

    return HypercubeAffinityRiskResult(
        dimension_d=d,
        coordinate_affinities=tuple(affs),
        hamming_risk_lower_bound=hamming_lb,
        normalized_per_bit_risk_floor=per_bit,
        single_shot_separable=all(a <= 1e-9 for a in affs),
        estimator_uncertainty_se=se,
    )


@dataclass(frozen=True)
class DeadlineInversionResult:
    """EN-ALG-31 (I-D-Deadline-A): Minimum and certified observation durations without extrapolation."""

    threshold_alpha: float
    t_min_point: float | None
    t_certified_lower_band: float | None
    point_status: str
    certified_status: str
    extrapolated: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-31",
            "threshold_alpha": self.threshold_alpha,
            "t_min_point": self.t_min_point,
            "t_certified_lower_band": self.t_certified_lower_band,
            "point_status": self.point_status,
            "certified_status": self.certified_status,
            "extrapolated": self.extrapolated,
            "bar_increment": self.bar_increment,
        }


def observation_deadline_inversion(
    durations: np.ndarray,
    criterion_values: np.ndarray,
    *,
    threshold_alpha: float,
    lower_confidence_band: np.ndarray | None = None,
) -> DeadlineInversionResult:
    """EN-ALG-31 (I-D-Deadline-A): Infimum duration A(t) >= alpha; returns NOT_REACHED if unmet."""
    t_arr = np.asarray(durations, dtype=float).reshape(-1)
    a_arr = np.asarray(criterion_values, dtype=float).reshape(-1)
    if t_arr.size == 0 or t_arr.size != a_arr.size:
        raise ValueError("durations and criterion_values must be non-empty of equal length")
    if not (np.isfinite(t_arr).all() and np.isfinite(a_arr).all() and math.isfinite(threshold_alpha)):
        raise ValueError("Non-finite durations, criterion values, or threshold_alpha")

    order = np.argsort(t_arr)
    t_ord = t_arr[order]
    a_ord = a_arr[order]

    hits_pt = np.flatnonzero(a_ord >= threshold_alpha)
    if hits_pt.size > 0:
        t_min: float | None = float(t_ord[int(hits_pt[0])])
        pt_status = "REACHED"
    else:
        t_min = None
        pt_status = "NOT_REACHED"

    if lower_confidence_band is None:
        t_cert = None
        cert_status = "LOWER_BAND_NOT_SUPPLIED"
    else:
        l_arr = np.asarray(lower_confidence_band, dtype=float).reshape(-1)
        if l_arr.size != t_arr.size or not np.isfinite(l_arr).all():
            raise ValueError("lower_confidence_band must match durations and be finite")
        l_ord = l_arr[order]
        hits_cert = np.flatnonzero(l_ord >= threshold_alpha)
        if hits_cert.size > 0:
            t_cert = float(t_ord[int(hits_cert[0])])
            cert_status = "CERTIFIED_REACHED"
        else:
            t_cert = None
            cert_status = "NOT_REACHED"

    return DeadlineInversionResult(
        threshold_alpha=threshold_alpha,
        t_min_point=t_min,
        t_certified_lower_band=t_cert,
        point_status=pt_status,
        certified_status=cert_status,
        extrapolated=False,
    )


@dataclass(frozen=True)
class NonlinearIdentifiabilityGapResult:
    """EN-ALG-32 (Em13-A + Fibre-Res-A): Global collision diameter vs local Jacobian null defect."""

    empirical_global_diameter_lower_bound: float
    mean_local_jacobian_defect: float
    max_local_jacobian_defect: float
    locally_identifiable_globally_ambiguous: bool
    global_uniqueness_certified: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-32",
            "empirical_global_diameter_lower_bound": self.empirical_global_diameter_lower_bound,
            "mean_local_jacobian_defect": self.mean_local_jacobian_defect,
            "max_local_jacobian_defect": self.max_local_jacobian_defect,
            "locally_identifiable_globally_ambiguous": self.locally_identifiable_globally_ambiguous,
            "global_uniqueness_certified": self.global_uniqueness_certified,
            "bar_increment": self.bar_increment,
        }


def nonlinear_identifiability_gap(
    sample_states: np.ndarray,
    obs_fn: Callable[[np.ndarray], np.ndarray],
    target_fn: Callable[[np.ndarray], np.ndarray],
    *,
    collision_epsilon: float = 0.05,
    target_ambiguity_floor: float = 0.25,
    fd_step: float = 1e-5,
) -> NonlinearIdentifiabilityGapResult:
    """EN-ALG-32: Contrast global non-injective folding (e.g. x^2 vs x) against local Jacobians."""
    X = np.asarray(sample_states, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n, d = X.shape
    if n < 2 or not np.isfinite(X).all() or collision_epsilon < 0.0 or fd_step <= 0.0:
        raise ValueError("Invalid sample_states or tolerances")

    F_vals = np.asarray([np.asarray(obs_fn(X[i]), dtype=float).reshape(-1) for i in range(n)])
    G_vals = np.asarray([np.asarray(target_fn(X[i]), dtype=float).reshape(-1) for i in range(n)])

    d_f = np.linalg.norm(F_vals[:, None, :] - F_vals[None, :, :], axis=-1)
    d_g = np.linalg.norm(G_vals[:, None, :] - G_vals[None, :, :], axis=-1)
    tri = np.triu_indices(n, k=1)
    coll = d_f[tri] <= collision_epsilon
    global_diam = float(np.max(d_g[tri][coll])) if np.any(coll) else 0.0

    local_defects: list[float] = []
    for i in range(n):
        x0 = X[i]
        jf_cols: list[np.ndarray] = []
        jg_cols: list[np.ndarray] = []
        for c in range(d):
            e_c = np.zeros(d, dtype=float)
            e_c[c] = fd_step
            df_c = (np.asarray(obs_fn(x0 + e_c)).reshape(-1) - np.asarray(obs_fn(x0 - e_c)).reshape(-1)) / (
                2.0 * fd_step
            )
            dg_c = (
                np.asarray(target_fn(x0 + e_c)).reshape(-1)
                - np.asarray(target_fn(x0 - e_c)).reshape(-1)
            ) / (2.0 * fd_step)
            jf_cols.append(df_c)
            jg_cols.append(dg_c)
        Jf = np.column_stack(jf_cols)
        Jg = np.column_stack(jg_cols)
        aud = joint_nullspace_defect(Jf, Jg, rtol=1e-7, atol=1e-9)
        local_defects.append(aud.relative_defect)

    mean_loc = float(np.mean(local_defects))
    max_loc = float(np.max(local_defects))
    loc_ok_glob_bad = (mean_loc <= 1e-3) and (global_diam >= target_ambiguity_floor)

    return NonlinearIdentifiabilityGapResult(
        empirical_global_diameter_lower_bound=global_diam,
        mean_local_jacobian_defect=mean_loc,
        max_local_jacobian_defect=max_loc,
        locally_identifiable_globally_ambiguous=loc_ok_glob_bad,
        global_uniqueness_certified=False,
    )


__all__ = [
    "ConditionalFibreRefinementResult",
    "DeadlineInversionResult",
    "EquivalencePartitionResult",
    "HiddenRuleBayesCeilingResult",
    "HypercubeAffinityRiskResult",
    "MinimalObservableSupplyResult",
    "NonlinearIdentifiabilityGapResult",
    "NullspaceAudit",
    "conditional_fibre_refinement",
    "hidden_rule_bayes_ceiling",
    "hypercube_affinity_risk_audit",
    "joint_nullspace_defect",
    "minimal_observable_supply",
    "nonlinear_identifiability_gap",
    "observation_deadline_inversion",
    "observational_equivalence_partition",
]
