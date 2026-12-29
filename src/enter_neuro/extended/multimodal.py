"""EN-ALG-57..64 and EN-ALG-77: Pipeline Ancestors, Contracts, Optimal-Transport LP, Transport Matrix."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import optimize, stats

from enter_neuro._version import BAR_INCREMENT
from enter_neuro.extended.contracts import ObservationContract


@dataclass(frozen=True)
class ScheduledAncestorAuditResult:
    """EN-ALG-57 (Psy04-B): Computational pipeline DAG ancestor leakage check."""

    target_node: str
    ancestors: tuple[str, ...]
    forbidden_ancestors_found: tuple[str, ...]
    future_timestamp_ancestors: tuple[str, ...]
    schedule_clean: bool
    causal_influence_established: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-57",
            "target_node": self.target_node,
            "ancestors": list(self.ancestors),
            "forbidden_ancestors_found": list(self.forbidden_ancestors_found),
            "future_timestamp_ancestors": list(self.future_timestamp_ancestors),
            "schedule_clean": self.schedule_clean,
            "causal_influence_established": self.causal_influence_established,
            "bar_increment": self.bar_increment,
        }


def scheduled_ancestor_audit(
    directed_edges: Sequence[tuple[str, str]],
    *,
    target_node: str,
    forbidden_nodes: Sequence[str] = (),
    node_timestamps: Mapping[str, float] | None = None,
) -> ScheduledAncestorAuditResult:
    """EN-ALG-57 (Psy04-B): Traverse pipeline DAG G=(V,E), verify acyclicity, and detect forbidden/future ancestors."""
    parents_of: dict[str, set[str]] = {}
    all_nodes: set[str] = {target_node}
    for u, v in directed_edges:
        su, sv = str(u), str(v)
        all_nodes.add(su)
        all_nodes.add(sv)
        if sv not in parents_of:
            parents_of[sv] = set()
        parents_of[sv].add(su)

    # Cycle detection via 3-color DFS
    color: dict[str, int] = {n: 0 for n in all_nodes}

    def _check_dag(n: str) -> None:
        color[n] = 1
        for p in parents_of[n] if n in parents_of else ():
            if color[p] == 1:
                raise ValueError(f"Cycle detected in computational pipeline graph involving {p!r}")
            if color[p] == 0:
                _check_dag(p)
        color[n] = 2

    for nd in sorted(all_nodes):
        if color[nd] == 0:
            _check_dag(nd)

    anc: set[str] = set()
    stack = list(parents_of[target_node]) if target_node in parents_of else []
    while stack:
        cur = stack.pop()
        if cur not in anc:
            anc.add(cur)
            if cur in parents_of:
                stack.extend(parents_of[cur])

    anc_sorted = tuple(sorted(anc))
    forb_set = {str(f) for f in forbidden_nodes}
    found_forb = tuple(sorted(anc & forb_set))

    fut_anc: list[str] = []
    if node_timestamps is not None and target_node in node_timestamps:
        t_target = float(node_timestamps[target_node])
        for a in anc_sorted:
            if a in node_timestamps and float(node_timestamps[a]) > t_target + 1e-12:
                fut_anc.append(a)

    return ScheduledAncestorAuditResult(
        target_node=target_node,
        ancestors=anc_sorted,
        forbidden_ancestors_found=found_forb,
        future_timestamp_ancestors=tuple(fut_anc),
        schedule_clean=(len(found_forb) == 0 and len(fut_anc) == 0),
        causal_influence_established=False,
    )


@dataclass(frozen=True)
class ObservationBoundaryAuditResult:
    """EN-ALG-58 (En03-A): Verify parity of observation contracts across compared pipelines."""

    contracts_equivalent: bool
    mismatched_dimensions: tuple[str, ...]
    representation_only_comparison_valid: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-58",
            "contracts_equivalent": self.contracts_equivalent,
            "mismatched_dimensions": list(self.mismatched_dimensions),
            "representation_only_comparison_valid": self.representation_only_comparison_valid,
            "bar_increment": self.bar_increment,
        }


def observation_boundary_audit(
    contract_a: ObservationContract,
    contract_b: ObservationContract,
) -> ObservationBoundaryAuditResult:
    """EN-ALG-58 (En03-A): Check if two pipelines share identical boundary restrictions."""
    mismatches: list[str] = []
    if set(contract_a.permitted_inputs) != set(contract_b.permitted_inputs):
        mismatches.append("permitted_inputs")
    if set(contract_a.target_outputs) != set(contract_b.target_outputs):
        mismatches.append("target_outputs")
    if contract_a.memory_policy != contract_b.memory_policy:
        mismatches.append("memory_policy")
    if set(contract_a.permitted_controls) != set(contract_b.permitted_controls):
        mismatches.append("permitted_controls")
    if contract_a.max_lookahead_steps != contract_b.max_lookahead_steps:
        mismatches.append("max_lookahead_steps")
    if contract_a.allows_subject_identity != contract_b.allows_subject_identity:
        mismatches.append("allows_subject_identity")
    if contract_a.allows_session_metadata != contract_b.allows_session_metadata:
        mismatches.append("allows_session_metadata")

    eq = len(mismatches) == 0
    return ObservationBoundaryAuditResult(
        contracts_equivalent=eq,
        mismatched_dimensions=tuple(mismatches),
        representation_only_comparison_valid=eq,
    )


@dataclass(frozen=True)
class MultimodalCouplingBoundsResult:
    """EN-ALG-59 (Big-Obs-Fibre-A): Exact LP Fréchet-Kantorovich bounds over Pi(p, q)."""

    f_min: float
    f_max: float
    independent_product_f: float
    ambiguity_width: float
    lp_converged: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-59",
            "f_min": self.f_min,
            "f_max": self.f_max,
            "independent_product_f": self.independent_product_f,
            "ambiguity_width": self.ambiguity_width,
            "lp_converged": self.lp_converged,
            "bar_increment": self.bar_increment,
        }


def multimodal_coupling_bounds(
    marginal_p: np.ndarray,
    marginal_q: np.ndarray,
    cost_matrix_c: np.ndarray,
) -> MultimodalCouplingBoundsResult:
    """EN-ALG-59 (Big-Obs-Fibre-A): Exact linear program min/max sum_{ij} C_{ij} pi_{ij} over Pi(p, q)."""
    p = np.asarray(marginal_p, dtype=float).reshape(-1)
    q = np.asarray(marginal_q, dtype=float).reshape(-1)
    C = np.asarray(cost_matrix_c, dtype=float)
    if C.shape != (p.size, q.size) or p.size < 2 or q.size < 2:
        raise ValueError("cost_matrix_c shape must match (len(p) >= 2, len(q) >= 2)")
    if np.any(p < 0.0) or np.any(q < 0.0) or float(p.sum()) <= 0.0 or float(q.sum()) <= 0.0:
        raise ValueError("Marginals must be nonnegative with positive sum")
    if not np.isfinite(C).all():
        raise ValueError("Non-finite cost_matrix_c")

    p_norm = p / float(p.sum())
    q_norm = q / float(q.sum())
    m, n = p_norm.size, q_norm.size
    n_vars = m * n

    # Equality constraints: row sums == p_norm, col sums (excluding last redundant row) == q_norm[:-1]
    A_eq = np.zeros((m + n - 1, n_vars), dtype=float)
    b_eq = np.zeros(m + n - 1, dtype=float)
    for i in range(m):
        A_eq[i, i * n : (i + 1) * n] = 1.0
        b_eq[i] = p_norm[i]
    for j in range(n - 1):
        A_eq[m + j, j::n] = 1.0
        b_eq[m + j] = q_norm[j]

    c_flat = C.reshape(-1)
    res_min = optimize.linprog(c_flat, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    res_max = optimize.linprog(-c_flat, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    if not (res_min.success and res_max.success):
        raise RuntimeError("Linear program failed to converge in multimodal_coupling_bounds")

    f_min = float(res_min.fun)
    f_max = float(-res_max.fun)
    f_indep = float(np.sum(np.outer(p_norm, q_norm) * C))

    return MultimodalCouplingBoundsResult(
        f_min=f_min,
        f_max=f_max,
        independent_product_f=f_indep,
        ambiguity_width=max(0.0, f_max - f_min),
        lp_converged=True,
    )


@dataclass(frozen=True)
class CrossModalRedundancySynergyResult:
    """EN-ALG-60: Held-out predictive interaction S_AB = G_AB - G_A - G_B."""

    gain_a: float
    gain_b: float
    gain_ab: float
    interaction_s_ab: float
    regime: str
    unique_pid_claimed: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-60",
            "gain_a": self.gain_a,
            "gain_b": self.gain_b,
            "gain_ab": self.gain_ab,
            "interaction_s_ab": self.interaction_s_ab,
            "regime": self.regime,
            "unique_pid_claimed": self.unique_pid_claimed,
            "bar_increment": self.bar_increment,
        }


def cross_modal_redundancy_synergy(
    *,
    baseline_risk_r0: float,
    risk_a: float,
    risk_b: float,
    risk_ab: float,
    additive_tol: float = 0.01,
) -> CrossModalRedundancySynergyResult:
    """EN-ALG-60: Operational predictive interaction S_AB = G_AB - G_A - G_B."""
    if not all(math.isfinite(v) for v in (baseline_risk_r0, risk_a, risk_b, risk_ab)):
        raise ValueError("All held-out risks must be finite")
    ga = float(baseline_risk_r0 - risk_a)
    gb = float(baseline_risk_r0 - risk_b)
    gab = float(baseline_risk_r0 - risk_ab)
    sab = gab - ga - gb
    if sab > additive_tol:
        reg = "SYNERGISTIC_SUPERADDITIVE_GAIN"
    elif sab < -additive_tol:
        reg = "REDUNDANT_OR_OVERLAPPING_GAIN"
    else:
        reg = "APPROXIMATELY_ADDITIVE"

    return CrossModalRedundancySynergyResult(
        gain_a=ga,
        gain_b=gb,
        gain_ab=gab,
        interaction_s_ab=sab,
        regime=reg,
        unique_pid_claimed=False,
    )


@dataclass(frozen=True)
class TemporalDirectionalityControlsResult:
    """EN-ALG-61: Forward lagged predictive r2 vs reverse-time, circular shift, common-driver, future placebo."""

    forward_lag_r2: float
    reverse_time_r2: float
    circular_shift_q95_r2: float
    common_driver_adjusted_r2: float
    future_placebo_r2: float
    directional_predictive_advantage: bool
    causal_identification_established: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-61",
            "forward_lag_r2": self.forward_lag_r2,
            "reverse_time_r2": self.reverse_time_r2,
            "circular_shift_q95_r2": self.circular_shift_q95_r2,
            "common_driver_adjusted_r2": self.common_driver_adjusted_r2,
            "future_placebo_r2": self.future_placebo_r2,
            "directional_predictive_advantage": self.directional_predictive_advantage,
            "causal_identification_established": self.causal_identification_established,
            "bar_increment": self.bar_increment,
        }


def temporal_directionality_controls(
    source_x: np.ndarray,
    target_y: np.ndarray,
    *,
    lag_tau: int = 1,
    common_driver_z: np.ndarray | None = None,
    n_shifts: int = 99,
    rng_seed: int = 20261229,
) -> TemporalDirectionalityControlsResult:
    """EN-ALG-61: Test Y_t <- X_{t-tau} controlling for Y_{t-tau} against reverse, shift, and driver controls."""
    x = np.asarray(source_x, dtype=float).reshape(-1)
    y = np.asarray(target_y, dtype=float).reshape(-1)
    if x.size != y.size or lag_tau < 1 or x.size < 4 * lag_tau + 16:
        raise ValueError("source_x and target_y must align with sufficient length for lag_tau")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite time series")

    def _partial_r2(target: np.ndarray, pred: np.ndarray, base: np.ndarray) -> float:
        Db = np.column_stack([np.ones(target.size), base])
        res_t = target - Db @ np.linalg.lstsq(Db, target, rcond=None)[0]
        res_p = pred - Db @ np.linalg.lstsq(Db, pred, rcond=None)[0]
        nt = float(np.linalg.norm(res_t))
        np_ = float(np.linalg.norm(res_p))
        if nt <= 1e-15 or np_ <= 1e-15:
            return 0.0
        r = float(np.dot(res_t, res_p) / (nt * np_))
        return r * r

    y_curr = y[lag_tau:]
    y_past = y[:-lag_tau]
    x_past = x[:-lag_tau]
    fwd_r2 = _partial_r2(y_curr, x_past, y_past)

    # Reverse-time X_t <- Y_{t-tau} | X_{t-tau}
    rev_r2 = _partial_r2(x[lag_tau:], y[:-lag_tau], x[:-lag_tau])

    # Future-input placebo: Y_{t-tau} <- X_t | Y_t
    fut_r2 = _partial_r2(y[:-lag_tau], x[lag_tau:], y[lag_tau:])

    # Circular shift null on x_past
    rng = np.random.default_rng(rng_seed)
    m_len = x_past.size
    shifts = rng.integers(lag_tau + 2, m_len - lag_tau - 1, size=n_shifts)
    null_r2 = np.asarray([_partial_r2(y_curr, np.roll(x_past, int(s)), y_past) for s in shifts])
    q95 = float(np.quantile(null_r2, 0.95))

    if common_driver_z is not None:
        z = np.asarray(common_driver_z, dtype=float).reshape(-1)
        if z.size != x.size or not np.isfinite(z).all():
            raise ValueError("common_driver_z must match series length and be finite")
        base_cz = np.column_stack([y_past, z[:-lag_tau]])
        cd_r2 = _partial_r2(y_curr, x_past, base_cz)
    else:
        cd_r2 = fwd_r2

    adv = (fwd_r2 > q95) and (fwd_r2 > rev_r2) and (cd_r2 > q95 * 0.5)

    return TemporalDirectionalityControlsResult(
        forward_lag_r2=fwd_r2,
        reverse_time_r2=rev_r2,
        circular_shift_q95_r2=q95,
        common_driver_adjusted_r2=cd_r2,
        future_placebo_r2=fut_r2,
        directional_predictive_advantage=adv,
        causal_identification_established=False,
    )


@dataclass(frozen=True)
class PopulationOverlapAuditResult:
    """EN-ALG-62 (Host-Transfer-A analogy): Density-ratio Kish N_eff and unsupported target fraction."""

    n_source: int
    kish_effective_sample_size: float
    effective_sample_fraction: float
    max_importance_weight: float
    unsupported_target_fraction: float
    clipped_ess_gain_ratio: float
    overlap_adequate: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-62",
            "n_source": self.n_source,
            "kish_effective_sample_size": self.kish_effective_sample_size,
            "effective_sample_fraction": self.effective_sample_fraction,
            "max_importance_weight": self.max_importance_weight,
            "unsupported_target_fraction": self.unsupported_target_fraction,
            "clipped_ess_gain_ratio": self.clipped_ess_gain_ratio,
            "overlap_adequate": self.overlap_adequate,
            "bar_increment": self.bar_increment,
        }


def population_overlap_audit(
    X_source: np.ndarray,
    X_target: np.ndarray,
    *,
    clip_percentile: float = 95.0,
) -> PopulationOverlapAuditResult:
    """EN-ALG-62: Estimate Gaussian/Mahalanobis density-ratio weights w(x) = p_target(x)/p_source(x)."""
    Xs = np.asarray(X_source, dtype=float)
    Xt = np.asarray(X_target, dtype=float)
    if Xs.ndim == 1:
        Xs = Xs.reshape(-1, 1)
    if Xt.ndim == 1:
        Xt = Xt.reshape(-1, 1)
    if Xs.shape[1] != Xt.shape[1] or Xs.shape[0] < 6 or Xt.shape[0] < 6:
        raise ValueError("X_source and X_target must share feature count with >= 6 samples each")
    if not (np.isfinite(Xs).all() and np.isfinite(Xt).all()):
        raise ValueError("Non-finite covariate matrices")

    d = Xs.shape[1]
    mu_s = np.mean(Xs, axis=0)
    mu_t = np.mean(Xt, axis=0)
    cov_s = np.cov(Xs, rowvar=False).reshape(d, d) + 1e-3 * np.eye(d)
    cov_t = np.cov(Xt, rowvar=False).reshape(d, d) + 1e-3 * np.eye(d)

    inv_s = np.linalg.inv(cov_s)
    inv_t = np.linalg.inv(cov_t)
    _, logdet_s = np.linalg.slogdet(cov_s)
    _, logdet_t = np.linalg.slogdet(cov_t)

    ds_sq = np.sum(((Xs - mu_s) @ inv_s) * (Xs - mu_s), axis=1)
    dt_sq = np.sum(((Xs - mu_t) @ inv_t) * (Xs - mu_t), axis=1)
    log_w = 0.5 * (logdet_s - logdet_t + ds_sq - dt_sq)
    log_w_shifted = np.clip(log_w - float(np.max(log_w)), -30.0, 0.0)
    w = np.exp(log_w_shifted)
    w = w * (float(Xs.shape[0]) / float(np.sum(w)))

    ess = float((np.sum(w) ** 2) / np.sum(w * w))
    cap = float(np.percentile(w, clip_percentile))
    w_clip = np.minimum(w, cap)
    ess_clip = float((np.sum(w_clip) ** 2) / np.sum(w_clip * w_clip))

    # Unsupported target points lying outside source 99% chi-square Mahalanobis ellipsoid
    chi2_99 = float(stats.chi2.ppf(0.99, df=d))
    tgt_mahal_in_src = np.sum(((Xt - mu_s) @ inv_s) * (Xt - mu_s), axis=1)
    unsupp = float(np.mean(tgt_mahal_in_src > chi2_99))

    frac = ess / float(Xs.shape[0])
    return PopulationOverlapAuditResult(
        n_source=int(Xs.shape[0]),
        kish_effective_sample_size=ess,
        effective_sample_fraction=frac,
        max_importance_weight=float(np.max(w)),
        unsupported_target_fraction=unsupp,
        clipped_ess_gain_ratio=float(ess_clip / max(ess, 1e-12)),
        overlap_adequate=(frac >= 0.25 and unsupp <= 0.20),
    )


@dataclass(frozen=True)
class MechanismNonuniquenessResult:
    """EN-ALG-63 (En03-A): Diameter of T(M) across observationally acceptable candidate models M_eps."""

    acceptable_model_indices: tuple[int, ...]
    acceptable_count: int
    mechanism_diameter: float | None
    ambiguous_within_family: bool
    uniqueness_outside_family_certified: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-63",
            "acceptable_model_indices": list(self.acceptable_model_indices),
            "acceptable_count": self.acceptable_count,
            "mechanism_diameter": self.mechanism_diameter,
            "ambiguous_within_family": self.ambiguous_within_family,
            "uniqueness_outside_family_certified": self.uniqueness_outside_family_certified,
            "bar_increment": self.bar_increment,
        }


def mechanism_nonuniqueness_audit(
    candidate_observable_predictions: Sequence[np.ndarray],
    observed_reference: np.ndarray,
    candidate_mechanism_quantities: Sequence[float],
    *,
    epsilon_obs: float,
    ambiguity_threshold: float = 0.25,
) -> MechanismNonuniquenessResult:
    """EN-ALG-63 (En03-A): Compute max_{M_i, M_j in M_eps} |T(M_i) - T(M_j)|."""
    k = len(candidate_observable_predictions)
    if k < 2 or len(candidate_mechanism_quantities) != k or epsilon_obs < 0.0:
        raise ValueError("Require >= 2 candidates with matching mechanism quantities and epsilon_obs >= 0")

    ref = np.asarray(observed_reference, dtype=float).reshape(-1)
    acc: list[int] = []
    for idx in range(k):
        pred = np.asarray(candidate_observable_predictions[idx], dtype=float).reshape(-1)
        if pred.size != ref.size:
            raise ValueError("Candidate prediction shape mismatch against observed_reference")
        dist = float(np.linalg.norm(pred - ref) / math.sqrt(float(max(ref.size, 1))))
        if dist <= epsilon_obs:
            acc.append(idx)

    if not acc:
        return MechanismNonuniquenessResult((), 0, None, False, False)

    t_vals = [float(candidate_mechanism_quantities[i]) for i in acc]
    diam = float(max(t_vals) - min(t_vals))
    return MechanismNonuniquenessResult(
        acceptable_model_indices=tuple(acc),
        acceptable_count=len(acc),
        mechanism_diameter=diam,
        ambiguous_within_family=(len(acc) >= 2 and diam >= ambiguity_threshold),
        uniqueness_outside_family_certified=False,
    )


@dataclass(frozen=True)
class MatchedInterventionContrastResult:
    """EN-ALG-64 (Psy03-D): Paired computational intervention contrast Delta = mean(Y(1) - Y(0))."""

    n_pairs: int
    mean_contrast_delta: float
    ci95_lower: float
    ci95_upper: float
    paired_t_pvalue: float
    sign_flip_perm_pvalue: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-64",
            "n_pairs": self.n_pairs,
            "mean_contrast_delta": self.mean_contrast_delta,
            "ci95_lower": self.ci95_lower,
            "ci95_upper": self.ci95_upper,
            "paired_t_pvalue": self.paired_t_pvalue,
            "sign_flip_perm_pvalue": self.sign_flip_perm_pvalue,
            "bar_increment": self.bar_increment,
        }


def matched_intervention_contrast(
    outcomes_control_y0: np.ndarray,
    outcomes_intervened_y1: np.ndarray,
    *,
    n_permutations: int = 499,
    rng_seed: int = 20261229,
) -> MatchedInterventionContrastResult:
    """EN-ALG-64: Exact input-matched computational contrast Y_i(1) - Y_i(0)."""
    y0 = np.asarray(outcomes_control_y0, dtype=float).reshape(-1)
    y1 = np.asarray(outcomes_intervened_y1, dtype=float).reshape(-1)
    if y0.size != y1.size or y0.size < 4 or not (np.isfinite(y0).all() and np.isfinite(y1).all()):
        raise ValueError("Aligned finite outcome vectors of length >= 4 required")

    diffs = y1 - y0
    n = diffs.size
    delta = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    se = sd / math.sqrt(float(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    if se > 1e-15:
        p_t = float(2.0 * stats.t.sf(abs(delta / se), df=n - 1))
    else:
        p_t = 0.0 if abs(delta) > 0.0 else 1.0

    rng = np.random.default_rng(rng_seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
    perm_means = np.abs(np.mean(signs * diffs[None, :], axis=1))
    p_perm = float((1 + int(np.count_nonzero(perm_means >= abs(delta) - 1e-12))) / float(1 + n_permutations))

    return MatchedInterventionContrastResult(
        n_pairs=int(n),
        mean_contrast_delta=delta,
        ci95_lower=delta - t_crit * se,
        ci95_upper=delta + t_crit * se,
        paired_t_pvalue=p_t,
        sign_flip_perm_pvalue=p_perm,
    )


@dataclass(frozen=True)
class NeuralEvidenceTransportMatrixResult:
    """EN-ALG-77 (NETM): Cross-cohort performance T_{ij} and target-relative gap G_{ij} = T_{jj} - T_{ij}."""

    cohort_names: tuple[str, ...]
    score_matrix_t: tuple[tuple[float, ...], ...]
    transfer_gap_matrix_g: tuple[tuple[float, ...], ...]
    max_asymmetry_gap: float
    worst_off_diagonal_transfer_gap: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-77",
            "cohort_names": list(self.cohort_names),
            "score_matrix_t": [list(r) for r in self.score_matrix_t],
            "transfer_gap_matrix_g": [list(r) for r in self.transfer_gap_matrix_g],
            "max_asymmetry_gap": self.max_asymmetry_gap,
            "worst_off_diagonal_transfer_gap": self.worst_off_diagonal_transfer_gap,
            "bar_increment": self.bar_increment,
        }


def neural_evidence_transport_matrix(
    score_matrix_t: np.ndarray,
    *,
    cohort_names: Sequence[str],
    task_identifiers: Sequence[str] | None = None,
) -> NeuralEvidenceTransportMatrixResult:
    """EN-ALG-77 (NETM): Build T_{ij} and G_{ij} = T_{jj} - T_{ij}, blocking incompatible task definitions."""
    T = np.asarray(score_matrix_t, dtype=float)
    m = len(cohort_names)
    if T.shape != (m, m) or m < 2 or not np.isfinite(T).all():
        raise ValueError("score_matrix_t must be finite square [M >= 2, M] matching cohort_names")
    if task_identifiers is not None:
        if len(task_identifiers) != m or len(set(str(x) for x in task_identifiers)) > 1:
            raise ValueError("Incompatible task_identifiers across cohorts; NETM refuses cross-task pooling")

    diag_target = np.diag(T)[None, :]  # T_{jj}
    G = diag_target - T
    asym = np.abs(G - G.T)
    off_mask = ~np.eye(m, dtype=bool)

    return NeuralEvidenceTransportMatrixResult(
        cohort_names=tuple(str(c) for c in cohort_names),
        score_matrix_t=tuple(tuple(float(T[i, j]) for j in range(m)) for i in range(m)),
        transfer_gap_matrix_g=tuple(tuple(float(G[i, j]) for j in range(m)) for i in range(m)),
        max_asymmetry_gap=float(np.max(asym[off_mask])),
        worst_off_diagonal_transfer_gap=float(np.max(G[off_mask])),
    )
