"""EN-ALG-65..68 and EN-ALG-70..72: Hierarchical Exchangeability, N_eff, Manski Bounds, Portfolio, Replication."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats

from enter_neuro._version import BAR_INCREMENT


@dataclass(frozen=True)
class HierarchicalExchangeabilityResult:
    """EN-ALG-65: Multi-level Dataset -> Site -> Participant -> Session -> Trial -> Window split audit."""

    overlapping_participants: tuple[str, ...]
    overlapping_sessions: tuple[str, ...]
    overlapping_stimuli: tuple[str, ...]
    adjacent_window_contaminations: int
    duplicate_sample_hashes: int
    exchangeability_valid: bool
    recommended_independent_unit: str
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-65",
            "overlapping_participants": list(self.overlapping_participants),
            "overlapping_sessions": list(self.overlapping_sessions),
            "overlapping_stimuli": list(self.overlapping_stimuli),
            "adjacent_window_contaminations": self.adjacent_window_contaminations,
            "duplicate_sample_hashes": self.duplicate_sample_hashes,
            "exchangeability_valid": self.exchangeability_valid,
            "recommended_independent_unit": self.recommended_independent_unit,
            "bar_increment": self.bar_increment,
        }


def hierarchical_exchangeability_audit(
    train_participants: Sequence[str],
    test_participants: Sequence[str],
    *,
    train_sessions: Sequence[str] = (),
    test_sessions: Sequence[str] = (),
    train_stimuli: Sequence[str] = (),
    test_stimuli: Sequence[str] = (),
    train_window_intervals: Sequence[tuple[str, float, float]] = (),
    test_window_intervals: Sequence[tuple[str, float, float]] = (),
    train_sample_hashes: Sequence[str] = (),
    test_sample_hashes: Sequence[str] = (),
    min_temporal_gap_s: float = 0.0,
) -> HierarchicalExchangeabilityResult:
    """EN-ALG-65: Audit participant, session, stimulus, adjacent-window, and duplicate-sample leakage."""
    if not train_participants or not test_participants:
        raise ValueError("Non-empty train_participants and test_participants required")

    ov_part = tuple(sorted({str(x) for x in train_participants} & {str(x) for x in test_participants}))
    ov_sess = tuple(sorted({str(x) for x in train_sessions} & {str(x) for x in test_sessions}))
    ov_stim = tuple(sorted({str(x) for x in train_stimuli} & {str(x) for x in test_stimuli}))
    dup_cnt = len({str(x) for x in train_sample_hashes} & {str(x) for x in test_sample_hashes})

    adj_contam = 0
    if train_window_intervals and test_window_intervals:
        by_rec: dict[str, list[tuple[float, float]]] = {}
        for rec_id, t0, t1 in train_window_intervals:
            rk = str(rec_id)
            if rk not in by_rec:
                by_rec[rk] = []
            by_rec[rk].append((float(t0), float(t1)))
        for rec_id, s0, s1 in test_window_intervals:
            rk = str(rec_id)
            if rk not in by_rec:
                continue
            for t0, t1 in by_rec[rk]:
                if not (float(s1) + min_temporal_gap_s <= t0 or t1 + min_temporal_gap_s <= float(s0)):
                    adj_contam += 1
                    break

    valid = (len(ov_part) == 0) and (len(ov_sess) == 0) and (adj_contam == 0) and (dup_cnt == 0)
    return HierarchicalExchangeabilityResult(
        overlapping_participants=ov_part,
        overlapping_sessions=ov_sess,
        overlapping_stimuli=ov_stim,
        adjacent_window_contaminations=adj_contam,
        duplicate_sample_hashes=dup_cnt,
        exchangeability_valid=valid,
        recommended_independent_unit="participant",
    )


@dataclass(frozen=True)
class ClusterEffectiveSampleSizeResult:
    """EN-ALG-66: Design-effect effective sample size N_eff = N / (1 + (m_bar - 1) * rho)."""

    nominal_n: int
    n_clusters: int
    intraclass_correlation_rho: float
    design_effect_deff: float
    effective_sample_size: float
    inflation_factor: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-66",
            "nominal_n": self.nominal_n,
            "n_clusters": self.n_clusters,
            "intraclass_correlation_rho": self.intraclass_correlation_rho,
            "design_effect_deff": self.design_effect_deff,
            "effective_sample_size": self.effective_sample_size,
            "inflation_factor": self.inflation_factor,
            "bar_increment": self.bar_increment,
        }


def cluster_effective_sample_size(
    *,
    n_clusters: int | None = None,
    cluster_size_m: int | None = None,
    intraclass_correlation_rho: float | None = None,
    values: np.ndarray | None = None,
    cluster_ids: Sequence[str] | None = None,
) -> ClusterEffectiveSampleSizeResult:
    """EN-ALG-66: Compute N_eff either from supplied (n_clusters, m, rho) or empirical one-way ANOVA ICC."""
    if values is not None and cluster_ids is not None:
        v = np.asarray(values, dtype=float).reshape(-1)
        if len(cluster_ids) != v.size or v.size < 4 or not np.isfinite(v).all():
            raise ValueError("Aligned finite values and cluster_ids required")
        groups: dict[str, list[float]] = {}
        for idx, cid in enumerate(cluster_ids):
            k = str(cid)
            if k not in groups:
                groups[k] = []
            groups[k].append(float(v[idx]))
        g_cnt = len(groups)
        if g_cnt < 2 or g_cnt == v.size:
            raise ValueError("Require 2 <= n_clusters < N to estimate intraclass correlation")

        n_tot = int(v.size)
        sizes = np.asarray([len(vals) for vals in groups.values()], dtype=float)
        grand_mean = float(np.mean(v))
        ss_between = sum(len(vals) * ((float(np.mean(vals)) - grand_mean) ** 2) for vals in groups.values())
        ss_within = sum(float(np.sum((np.asarray(vals) - float(np.mean(vals))) ** 2)) for vals in groups.values())
        ms_b = ss_between / float(g_cnt - 1)
        ms_w = ss_within / float(n_tot - g_cnt)
        n0 = (float(n_tot) - float(np.sum(sizes * sizes) / float(n_tot))) / float(g_cnt - 1)
        denom_icc = ms_b + (n0 - 1.0) * ms_w
        rho = max(0.0, min(1.0, (ms_b - ms_w) / denom_icc)) if denom_icc > 1e-18 else 0.0
        # Kish unequal-cluster design effect weight m_eff = (sum m_g^2) / N
        m_eff = float(np.sum(sizes * sizes) / float(n_tot))
    else:
        if n_clusters is None or cluster_size_m is None or intraclass_correlation_rho is None:
            raise ValueError("Supply either (values, cluster_ids) or (n_clusters, cluster_size_m, intraclass_correlation_rho)")
        if n_clusters < 1 or cluster_size_m < 1 or not (0.0 <= intraclass_correlation_rho <= 1.0):
            raise ValueError("Require n_clusters >= 1, cluster_size_m >= 1, and rho in [0, 1]")
        g_cnt = int(n_clusters)
        m_eff = float(cluster_size_m)
        n_tot = int(g_cnt * int(cluster_size_m))
        rho = float(intraclass_correlation_rho)

    deff = 1.0 + (m_eff - 1.0) * rho
    n_eff = float(n_tot) / deff
    return ClusterEffectiveSampleSizeResult(
        nominal_n=n_tot,
        n_clusters=g_cnt,
        intraclass_correlation_rho=rho,
        design_effect_deff=deff,
        effective_sample_size=n_eff,
        inflation_factor=deff,
    )


@dataclass(frozen=True)
class MissingnessSensitivityEnvelopeResult:
    """EN-ALG-67: Manski sharp worst-case mean bounds [(1-p)mu_obs + p*a, (1-p)mu_obs + p*b]."""

    observed_count: int
    missing_count: int
    missing_fraction_p: float
    observed_mean: float
    manski_lower_bound: float
    manski_upper_bound: float
    envelope_width: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-67",
            "observed_count": self.observed_count,
            "missing_count": self.missing_count,
            "missing_fraction_p": self.missing_fraction_p,
            "observed_mean": self.observed_mean,
            "manski_lower_bound": self.manski_lower_bound,
            "manski_upper_bound": self.manski_upper_bound,
            "envelope_width": self.envelope_width,
            "bar_increment": self.bar_increment,
        }


def missingness_sensitivity_envelope(
    values_with_nan: np.ndarray,
    *,
    bound_a: float,
    bound_b: float,
) -> MissingnessSensitivityEnvelopeResult:
    """EN-ALG-67: Compute worst-case target mean interval without MCAR/MAR assumptions."""
    if not (math.isfinite(bound_a) and math.isfinite(bound_b)) or bound_a > bound_b:
        raise ValueError("Require finite bounds bound_a <= bound_b")
    arr = np.asarray(values_with_nan, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError("Non-empty values_with_nan required")

    obs_mask = np.isfinite(arr)
    n_obs = int(np.count_nonzero(obs_mask))
    if n_obs == 0:
        return MissingnessSensitivityEnvelopeResult(
            0, int(arr.size), 1.0, 0.5 * (bound_a + bound_b), bound_a, bound_b, bound_b - bound_a
        )

    obs_vals = arr[obs_mask]
    if np.any(obs_vals < bound_a - 1e-9) or np.any(obs_vals > bound_b + 1e-9):
        raise ValueError("Observed values fall outside declared [bound_a, bound_b]")

    mu_obs = float(np.mean(obs_vals))
    n_miss = int(arr.size - n_obs)
    p = float(n_miss / float(arr.size))
    lo = (1.0 - p) * mu_obs + p * bound_a
    hi = (1.0 - p) * mu_obs + p * bound_b

    return MissingnessSensitivityEnvelopeResult(
        observed_count=n_obs,
        missing_count=n_miss,
        missing_fraction_p=p,
        observed_mean=mu_obs,
        manski_lower_bound=lo,
        manski_upper_bound=hi,
        envelope_width=hi - lo,
    )


@dataclass(frozen=True)
class GroupwiseCalibrationShiftResult:
    """EN-ALG-68: Overall and group-specific ECE, Brier, and small-group support gating."""

    overall_ece: float
    overall_brier: float
    group_ece: dict[str, float | str]
    group_counts: dict[str, int]
    worst_supported_group_ece: float | None
    calibration_shift_gap: float | None
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-68",
            "overall_ece": self.overall_ece,
            "overall_brier": self.overall_brier,
            "group_ece": dict(self.group_ece),
            "group_counts": dict(self.group_counts),
            "worst_supported_group_ece": self.worst_supported_group_ece,
            "calibration_shift_gap": self.calibration_shift_gap,
            "bar_increment": self.bar_increment,
        }


def _ece_1d(probs: np.ndarray, labels: np.ndarray, n_bins: int) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        if b < n_bins - 1:
            m = (probs >= edges[b]) & (probs < edges[b + 1])
        else:
            m = (probs >= edges[b]) & (probs <= edges[b + 1])
        cnt = int(np.count_nonzero(m))
        if cnt > 0:
            ece += (cnt / float(probs.size)) * abs(float(np.mean(labels[m]) - np.mean(probs[m])))
    return ece


def groupwise_calibration_shift(
    probs: np.ndarray,
    binary_labels: np.ndarray,
    groups: Sequence[str],
    *,
    n_bins: int = 10,
    min_group_size: int = 8,
) -> GroupwiseCalibrationShiftResult:
    """EN-ALG-68: Compute per-group ECE, marking under-sampled groups INSUFFICIENT_SUPPORT."""
    p = np.asarray(probs, dtype=float).reshape(-1)
    y = np.asarray(binary_labels, dtype=float).reshape(-1)
    if p.size != y.size or len(groups) != p.size or p.size < 4 or n_bins < 2:
        raise ValueError("Aligned probs, binary_labels, and groups required")
    if not (np.isfinite(p).all() and np.isfinite(y).all()) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probs must be finite in [0, 1]")

    overall_ece = _ece_1d(p, y, n_bins)
    overall_brier = float(np.mean((p - y) ** 2))

    g_strs = [str(g) for g in groups]
    g_ece: dict[str, float | str] = {}
    g_cnt: dict[str, int] = {}
    supported_vals: list[float] = []

    for g in sorted(set(g_strs)):
        mask = np.asarray([x == g for x in g_strs], dtype=bool)
        cnt = int(np.count_nonzero(mask))
        g_cnt[g] = cnt
        if cnt < min_group_size:
            g_ece[g] = "INSUFFICIENT_SUPPORT"
        else:
            val = _ece_1d(p[mask], y[mask], min(n_bins, max(2, cnt // 3)))
            g_ece[g] = val
            supported_vals.append(val)

    worst = max(supported_vals) if supported_vals else None
    shift = (max(supported_vals) - min(supported_vals)) if len(supported_vals) >= 2 else None

    return GroupwiseCalibrationShiftResult(
        overall_ece=overall_ece,
        overall_brier=overall_brier,
        group_ece=g_ece,
        group_counts=g_cnt,
        worst_supported_group_ece=worst,
        calibration_shift_gap=shift,
    )


@dataclass(frozen=True)
class SequentialEvidencePortfolioResult:
    """EN-ALG-70 (Math07-A analogy): Convex-weighted e-process portfolio E_t = sum_j w_j E_t^(j)."""

    n_streams: int
    n_steps: int
    terminal_portfolio_e: float
    running_max_portfolio_e: float
    anytime_p_bound: float
    rejects_null_at_alpha: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-70",
            "n_streams": self.n_streams,
            "n_steps": self.n_steps,
            "terminal_portfolio_e": self.terminal_portfolio_e,
            "running_max_portfolio_e": self.running_max_portfolio_e,
            "anytime_p_bound": self.anytime_p_bound,
            "rejects_null_at_alpha": self.rejects_null_at_alpha,
            "bar_increment": self.bar_increment,
        }


def sequential_evidence_portfolio(
    e_process_streams: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    alpha: float = 0.05,
) -> SequentialEvidencePortfolioResult:
    """EN-ALG-70: Monitor convex combination sum_j w_j E_t^(j) >= 1/alpha (never multiplying dependent streams)."""
    E = np.asarray(e_process_streams, dtype=float)
    if E.ndim != 2 or min(E.shape) == 0 or not np.isfinite(E).all() or np.any(E < 0.0):
        raise ValueError("e_process_streams [J, T] must be finite nonnegative e-values")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")

    n_streams, n_steps = E.shape
    if weights is None:
        w = np.full(n_streams, 1.0 / float(n_streams), dtype=float)
    else:
        w = np.asarray(weights, dtype=float).reshape(-1)
        if w.size != n_streams or np.any(w < 0.0) or not np.isclose(float(w.sum()), 1.0, atol=1e-6):
            raise ValueError("weights must be nonnegative of length J summing to 1.0")
        w = w / float(w.sum())

    portfolio = w @ E  # [T]
    term_e = float(portfolio[-1])
    max_e = float(np.max(portfolio))
    p_any = min(1.0, 1.0 / max(max_e, 1.0))

    return SequentialEvidencePortfolioResult(
        n_streams=n_streams,
        n_steps=n_steps,
        terminal_portfolio_e=term_e,
        running_max_portfolio_e=max_e,
        anytime_p_bound=p_any,
        rejects_null_at_alpha=(max_e >= 1.0 / alpha),
    )


@dataclass(frozen=True)
class NestedUncertaintyPropagationResult:
    """EN-ALG-71: Nested participant-grouped bootstrap and hierarchical variance components."""

    point_estimate: float
    ci95_lower: float
    ci95_upper: float
    between_participant_var: float
    between_session_var: float
    within_session_window_var: float
    participant_var_share: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-71",
            "point_estimate": self.point_estimate,
            "ci95_lower": self.ci95_lower,
            "ci95_upper": self.ci95_upper,
            "between_participant_var": self.between_participant_var,
            "between_session_var": self.between_session_var,
            "within_session_window_var": self.within_session_window_var,
            "participant_var_share": self.participant_var_share,
            "bar_increment": self.bar_increment,
        }


def nested_uncertainty_propagation(
    window_metrics: np.ndarray,
    participant_ids: Sequence[str],
    session_ids: Sequence[str],
    *,
    estimator_fn: Callable[[np.ndarray], float] | None = None,
    n_bootstrap: int = 200,
    rng_seed: int = 20261229,
) -> NestedUncertaintyPropagationResult:
    """EN-ALG-71: Participant-cluster nested bootstrap + 3-level variance decomposition."""
    y = np.asarray(window_metrics, dtype=float).reshape(-1)
    if len(participant_ids) != y.size or len(session_ids) != y.size or y.size < 6 or not np.isfinite(y).all():
        raise ValueError("Aligned finite window_metrics, participant_ids, and session_ids required")

    fn = (lambda arr: float(np.mean(arr))) if estimator_fn is None else estimator_fn
    pt_est = float(fn(y))

    by_part: dict[str, dict[str, list[float]]] = {}
    for idx in range(y.size):
        pk = str(participant_ids[idx])
        sk = f"{pk}::{session_ids[idx]}"
        if pk not in by_part:
            by_part[pk] = {}
        if sk not in by_part[pk]:
            by_part[pk][sk] = []
        by_part[pk][sk].append(float(y[idx]))

    p_keys = sorted(by_part)
    if len(p_keys) < 2:
        raise ValueError("Require >= 2 participants for nested uncertainty propagation")

    part_means = np.asarray([np.mean([v for sv in by_part[p].values() for v in sv]) for p in p_keys])
    var_part = float(np.var(part_means, ddof=1))

    sess_devs: list[float] = []
    win_devs: list[float] = []
    for p in p_keys:
        pm = float(np.mean([v for sv in by_part[p].values() for v in sv]))
        for s_vals in by_part[p].values():
            sm = float(np.mean(s_vals))
            sess_devs.append((sm - pm) ** 2)
            for v in s_vals:
                win_devs.append((v - sm) ** 2)

    var_sess = float(np.mean(sess_devs)) if sess_devs else 0.0
    var_win = float(np.mean(win_devs)) if win_devs else 0.0
    tot_v = var_part + var_sess + var_win
    share = (var_part / tot_v) if tot_v > 1e-18 else 0.0

    # Nested bootstrap: outer resample participants, inner resample sessions within participant
    rng = np.random.default_rng(rng_seed)
    boot_ests = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        sampled_p = rng.choice(len(p_keys), size=len(p_keys), replace=True)
        draw: list[float] = []
        for pidx in sampled_p:
            s_dict = by_part[p_keys[int(pidx)]]
            s_list = list(s_dict.values())
            sampled_s = rng.choice(len(s_list), size=len(s_list), replace=True)
            for sidx in sampled_s:
                w_arr = np.asarray(s_list[int(sidx)], dtype=float)
                w_draw = rng.choice(w_arr, size=w_arr.size, replace=True)
                draw.extend(w_draw.tolist())
        boot_ests[b] = float(fn(np.asarray(draw, dtype=float)))

    return NestedUncertaintyPropagationResult(
        point_estimate=pt_est,
        ci95_lower=float(np.quantile(boot_ests, 0.025)),
        ci95_upper=float(np.quantile(boot_ests, 0.975)),
        between_participant_var=var_part,
        between_session_var=var_sess,
        within_session_window_var=var_win,
        participant_var_share=share,
    )


@dataclass(frozen=True)
class ReplicationConsistencyResult:
    """EN-ALG-72 (Math08-A-v3 analogy): Inverse-variance summary, Cochran's Q, I^2, and estimand guard."""

    k_cohorts: int
    fixed_effect_estimate: float
    fixed_effect_se: float
    random_effects_estimate: float
    random_effects_se: float
    cochran_q: float
    cochran_q_pvalue: float
    i_squared_percent: float
    sign_consistent: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-72",
            "k_cohorts": self.k_cohorts,
            "fixed_effect_estimate": self.fixed_effect_estimate,
            "fixed_effect_se": self.fixed_effect_se,
            "random_effects_estimate": self.random_effects_estimate,
            "random_effects_se": self.random_effects_se,
            "cochran_q": self.cochran_q,
            "cochran_q_pvalue": self.cochran_q_pvalue,
            "i_squared_percent": self.i_squared_percent,
            "sign_consistent": self.sign_consistent,
            "bar_increment": self.bar_increment,
        }


def replication_consistency_audit(
    cohort_estimates: np.ndarray,
    cohort_standard_errors: np.ndarray,
    *,
    estimand_labels: Sequence[str] | None = None,
    independent_datasets: bool = True,
) -> ReplicationConsistencyResult:
    """EN-ALG-72: Pool compatible independent cohort estimates with Q and DerSimonian-Laird tau^2."""
    if not independent_datasets:
        raise ValueError("replication_consistency_audit refuses overlapping/non-independent datasets")
    theta = np.asarray(cohort_estimates, dtype=float).reshape(-1)
    se = np.asarray(cohort_standard_errors, dtype=float).reshape(-1)
    if theta.size != se.size or theta.size < 2:
        raise ValueError("Require >= 2 aligned cohort estimates and standard errors")
    if not (np.isfinite(theta).all() and np.isfinite(se).all()) or np.any(se <= 0.0):
        raise ValueError("Standard errors must be finite and strictly positive")
    if estimand_labels is not None:
        if len(estimand_labels) != theta.size or len(set(str(e) for e in estimand_labels)) > 1:
            raise ValueError("Incompatible estimand_labels across cohorts; aggregation refused")

    k = theta.size
    w = 1.0 / (se * se)
    w_sum = float(np.sum(w))
    theta_fe = float(np.sum(w * theta) / w_sum)
    se_fe = math.sqrt(1.0 / w_sum)

    q_stat = float(np.sum(w * ((theta - theta_fe) ** 2)))
    df = k - 1
    q_pval = float(stats.chi2.sf(q_stat, df=df))
    i2 = max(0.0, 100.0 * (q_stat - float(df)) / q_stat) if q_stat > 0.0 else 0.0

    c_denom = w_sum - float(np.sum(w * w) / w_sum)
    tau2 = max(0.0, (q_stat - float(df)) / c_denom) if c_denom > 1e-15 else 0.0
    w_re = 1.0 / (se * se + tau2)
    theta_re = float(np.sum(w_re * theta) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    sign_ok = bool(np.all(theta > 0.0) or np.all(theta < 0.0))

    return ReplicationConsistencyResult(
        k_cohorts=int(k),
        fixed_effect_estimate=theta_fe,
        fixed_effect_se=se_fe,
        random_effects_estimate=theta_re,
        random_effects_se=se_re,
        cochran_q=q_stat,
        cochran_q_pvalue=q_pval,
        i_squared_percent=i2,
        sign_consistent=sign_ok,
    )
