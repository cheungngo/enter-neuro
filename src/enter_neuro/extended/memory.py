"""EN-ALG-33..40: Temporal Memory, Access Accounting, Population Recovery, and Multirate Gramians."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import linalg

from enter_neuro._version import BAR_INCREMENT
from enter_neuro.extended.contracts import ObservationContract


@dataclass(frozen=True)
class CompleteAccessibleMemoryResult:
    """EN-ALG-33 (Psy04-B): Inventory actual decoder state M_t = (Z_t, H_t, C_t, S_t, A_t)."""

    undeclared_channels: tuple[str, ...]
    future_leakage_detected: bool
    unreset_hidden_state_across_units: bool
    token_only_score: float
    complete_state_score: float
    metadata_only_score: float
    unexplained_side_channel_gain: float
    contract_compliant: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-33",
            "undeclared_channels": list(self.undeclared_channels),
            "future_leakage_detected": self.future_leakage_detected,
            "unreset_hidden_state_across_units": self.unreset_hidden_state_across_units,
            "token_only_score": self.token_only_score,
            "complete_state_score": self.complete_state_score,
            "metadata_only_score": self.metadata_only_score,
            "unexplained_side_channel_gain": self.unexplained_side_channel_gain,
            "contract_compliant": self.contract_compliant,
            "bar_increment": self.bar_increment,
        }


def complete_accessible_memory_audit(
    contract: ObservationContract,
    *,
    actual_inputs: Sequence[str],
    actual_lookahead_steps: int,
    hidden_state_reset_between_units: bool,
    token_only_score: float,
    complete_state_score: float,
    metadata_only_score: float,
    chance_baseline_score: float = 0.5,
    side_channel_tolerance: float = 0.05,
) -> CompleteAccessibleMemoryResult:
    """EN-ALG-33 (Psy04-B): Detect undeclared decoder inputs, unreset state, or metadata shortcuts."""
    permitted = set(contract.permitted_inputs) | set(contract.permitted_controls)
    if contract.allows_subject_identity:
        permitted.add("subject_id")
    if contract.allows_session_metadata:
        permitted.add("session_id")

    undeclared = tuple(sorted(set(str(x) for x in actual_inputs) - permitted))
    future_leak = actual_lookahead_steps > contract.max_lookahead_steps
    unreset = (contract.memory_policy == "RESET_PER_UNIT") and (not hidden_state_reset_between_units)
    side_gain = max(0.0, float(complete_state_score - token_only_score))
    meta_leak = (not contract.allows_subject_identity and not contract.allows_session_metadata) and (
        (metadata_only_score - chance_baseline_score) > side_channel_tolerance
    )

    compliant = (
        len(undeclared) == 0
        and not future_leak
        and not unreset
        and not meta_leak
        and side_gain <= side_channel_tolerance
    )

    return CompleteAccessibleMemoryResult(
        undeclared_channels=undeclared,
        future_leakage_detected=future_leak,
        unreset_hidden_state_across_units=unreset,
        token_only_score=float(token_only_score),
        complete_state_score=float(complete_state_score),
        metadata_only_score=float(metadata_only_score),
        unexplained_side_channel_gain=side_gain,
        contract_compliant=compliant,
    )


@dataclass(frozen=True)
class DelayedQueryBenchmarkResult:
    """EN-ALG-34 (Psy04-A): Two-bit delayed-query bottleneck software benchmark."""

    n_trials: int
    two_state_memory_accuracy: float
    four_state_complete_accuracy: float
    theoretical_two_state_ceiling: float
    respects_two_state_ceiling: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-34",
            "n_trials": self.n_trials,
            "two_state_memory_accuracy": self.two_state_memory_accuracy,
            "four_state_complete_accuracy": self.four_state_complete_accuracy,
            "theoretical_two_state_ceiling": self.theoretical_two_state_ceiling,
            "respects_two_state_ceiling": self.respects_two_state_ceiling,
            "bar_increment": self.bar_increment,
        }


def delayed_query_benchmark(
    *,
    n_trials: int = 2000,
    rng_seed: int = 20261229,
) -> DelayedQueryBenchmarkResult:
    """EN-ALG-34 (Psy04-A): Controlled 2-bit Bernoulli delayed-query benchmark (ceiling 3/4 = 0.75)."""
    if n_trials < 50:
        raise ValueError("n_trials must be >= 50")
    rng = np.random.default_rng(rng_seed)
    x1 = rng.integers(0, 2, size=n_trials)
    x2 = rng.integers(0, 2, size=n_trials)
    q = rng.integers(0, 2, size=n_trials)  # revealed strictly after encoding
    y_true = np.where(q == 0, x1, x2)

    # Optimal 1-bit (2-state) pre-query classical memory stores X1; answers X1 if Q==0 else fixed 0
    mem_2state = x1
    y_hat_2state = np.where(q == 0, mem_2state, 0)
    acc_2 = float(np.mean(y_hat_2state == y_true))

    # 2-bit (4-state) classical memory stores 2*X1 + X2 -> exact 1.0 recovery
    mem_4state = 2 * x1 + x2
    y_hat_4state = np.where(q == 0, mem_4state // 2, mem_4state % 2)
    acc_4 = float(np.mean(y_hat_4state == y_true))

    ceiling = 0.75
    se_tol = 3.0 * math.sqrt(ceiling * (1.0 - ceiling) / float(n_trials))
    return DelayedQueryBenchmarkResult(
        n_trials=n_trials,
        two_state_memory_accuracy=acc_2,
        four_state_complete_accuracy=acc_4,
        theoretical_two_state_ceiling=ceiling,
        respects_two_state_ceiling=(acc_2 <= ceiling + se_tol),
    )


@dataclass(frozen=True)
class QueryFreshnessResult:
    """EN-ALG-35 (Psy04-B): Pre-query predictability and schedule determinism check."""

    oof_prequery_accuracy: float
    chance_accuracy: float
    estimated_mi_bits: float
    schedule_lag1_autocorrelation: float
    query_fresh_and_unpredictable: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-35",
            "oof_prequery_accuracy": self.oof_prequery_accuracy,
            "chance_accuracy": self.chance_accuracy,
            "estimated_mi_bits": self.estimated_mi_bits,
            "schedule_lag1_autocorrelation": self.schedule_lag1_autocorrelation,
            "query_fresh_and_unpredictable": self.query_fresh_and_unpredictable,
            "bar_increment": self.bar_increment,
        }


def query_freshness_audit(
    pre_query_features: np.ndarray,
    queries_binary: np.ndarray,
    *,
    groups: Sequence[str] | None = None,
) -> QueryFreshnessResult:
    """EN-ALG-35 (Psy04-B): Verify delayed queries Q are unpredictable from pre-query Z_pre or schedule."""
    Z = np.asarray(pre_query_features, dtype=float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    q = np.asarray(queries_binary, dtype=int).reshape(-1)
    if Z.shape[0] != q.size or q.size < 12 or not set(np.unique(q)).issubset({0, 1}):
        raise ValueError("pre_query_features and binary queries_binary {0,1} must align with n >= 12")
    if not np.isfinite(Z).all():
        raise ValueError("Non-finite pre_query_features")

    n = q.size
    if groups is not None and len(set(groups)) >= 2:
        uniq = list(dict.fromkeys(str(g) for g in groups))
        n_folds = min(5, len(uniq))
        g_map = {g: i % n_folds for i, g in enumerate(uniq)}
        folds = np.asarray([g_map[str(g)] for g in groups], dtype=int)
    else:
        n_folds = 4
        folds = np.arange(n, dtype=int) % n_folds

    preds = np.empty(n, dtype=int)
    for f in range(n_folds):
        te = folds == f
        tr = ~te
        # Nearest-centroid linear classifier on training fold
        q_tr = q[tr]
        if np.all(q_tr == 0) or np.all(q_tr == 1):
            preds[te] = int(np.round(np.mean(q_tr)))
        else:
            c0 = np.mean(Z[tr][q_tr == 0], axis=0)
            c1 = np.mean(Z[tr][q_tr == 1], axis=0)
            d0 = np.linalg.norm(Z[te] - c0[None, :], axis=1)
            d1 = np.linalg.norm(Z[te] - c1[None, :], axis=1)
            preds[te] = (d1 < d0).astype(int)

    acc = float(np.mean(preds == q))
    p1 = float(np.mean(q))
    chance = max(p1, 1.0 - p1)
    qf = q.astype(float)
    lag1 = (
        float(np.corrcoef(qf[:-1], qf[1:])[0, 1])
        if float(np.std(qf[:-1])) > 1e-12 and float(np.std(qf[1:])) > 1e-12
        else 0.0
    )

    # Empirical plug-in mutual information I(Q; Q_hat)
    mi = 0.0
    for qv in (0, 1):
        for pv in (0, 1):
            p_qp = float(np.mean((q == qv) & (preds == pv)))
            p_q = float(np.mean(q == qv))
            p_p = float(np.mean(preds == pv))
            if p_qp > 0.0 and p_q > 0.0 and p_p > 0.0:
                mi += p_qp * math.log2(p_qp / (p_q * p_p))

    tol = 2.58 * math.sqrt(chance * (1.0 - chance) / float(n))
    fresh = (acc <= chance + tol) and (abs(lag1) <= 3.0 / math.sqrt(float(n)))

    return QueryFreshnessResult(
        oof_prequery_accuracy=acc,
        chance_accuracy=chance,
        estimated_mi_bits=max(0.0, mi),
        schedule_lag1_autocorrelation=lag1,
        query_fresh_and_unpredictable=fresh,
    )


@dataclass(frozen=True)
class PersistentRegisterControlResult:
    """EN-ALG-36 (Psy03-C + En03-A): 4-arm persistence vs shuffled-history control."""

    reset_state_score: float
    persistent_state_score: float
    declared_classical_memory_score: float
    shuffled_history_score: float
    persistence_gain: float
    genuine_temporal_context_gain: float
    storage_mechanism_uniquely_identified: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-36",
            "reset_state_score": self.reset_state_score,
            "persistent_state_score": self.persistent_state_score,
            "declared_classical_memory_score": self.declared_classical_memory_score,
            "shuffled_history_score": self.shuffled_history_score,
            "persistence_gain": self.persistence_gain,
            "genuine_temporal_context_gain": self.genuine_temporal_context_gain,
            "storage_mechanism_uniquely_identified": self.storage_mechanism_uniquely_identified,
            "bar_increment": self.bar_increment,
        }


def persistent_register_control(
    *,
    reset_state_score: float,
    persistent_state_score: float,
    declared_classical_memory_score: float,
    shuffled_history_score: float,
) -> PersistentRegisterControlResult:
    """EN-ALG-36: Separate genuine ordered history gain from static drift/shuffled-history artifacts."""
    vals = (
        reset_state_score,
        persistent_state_score,
        declared_classical_memory_score,
        shuffled_history_score,
    )
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("All four control scores must be finite")

    return PersistentRegisterControlResult(
        reset_state_score=float(reset_state_score),
        persistent_state_score=float(persistent_state_score),
        declared_classical_memory_score=float(declared_classical_memory_score),
        shuffled_history_score=float(shuffled_history_score),
        persistence_gain=float(persistent_state_score - reset_state_score),
        genuine_temporal_context_gain=float(persistent_state_score - shuffled_history_score),
        storage_mechanism_uniquely_identified=False,
    )


@dataclass(frozen=True)
class DistributedPopulationRecoveryResult:
    """EN-ALG-37 (Math02-B): Scaling curve A(k) across channel subset sizes."""

    subset_sizes_k: tuple[int, ...]
    random_subset_r2: tuple[float, ...]
    contiguous_subset_r2: tuple[float, ...]
    diversity_subset_r2: tuple[float, ...]
    single_channel_mean_r2: float
    full_population_r2: float
    distributed_synergy_gain: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-37",
            "subset_sizes_k": list(self.subset_sizes_k),
            "random_subset_r2": list(self.random_subset_r2),
            "contiguous_subset_r2": list(self.contiguous_subset_r2),
            "diversity_subset_r2": list(self.diversity_subset_r2),
            "single_channel_mean_r2": self.single_channel_mean_r2,
            "full_population_r2": self.full_population_r2,
            "distributed_synergy_gain": self.distributed_synergy_gain,
            "bar_increment": self.bar_increment,
        }


def distributed_population_recovery(
    X_channels: np.ndarray,
    y_target: np.ndarray,
    *,
    subset_sizes: Sequence[int] | None = None,
    n_draws: int = 8,
    rng_seed: int = 20261229,
) -> DistributedPopulationRecoveryResult:
    """EN-ALG-37 (Math02-B): Compare single-channel, random, contiguous, diversity, and full recovery."""
    X = np.asarray(X_channels, dtype=float)
    y = np.asarray(y_target, dtype=float).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.size or X.shape[0] < 10 or X.shape[1] < 2:
        raise ValueError("X_channels [N >= 10, C >= 2] and y_target [N] must align")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite X_channels or y_target")

    n, c_tot = X.shape
    split = n // 2
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))

    def _eval_cols(cols: Sequence[int]) -> float:
        if ss_tot <= 1e-18:
            return 0.0
        sub_tr = np.column_stack([np.ones(X_tr.shape[0]), X_tr[:, cols]])
        sub_te = np.column_stack([np.ones(X_te.shape[0]), X_te[:, cols]])
        reg = 1e-2 * np.eye(sub_tr.shape[1])
        reg[0, 0] = 0.0
        w = np.linalg.solve(sub_tr.T @ sub_tr + reg, sub_tr.T @ y_tr)
        pred = sub_te @ w
        return max(0.0, 1.0 - float(np.sum((y_te - pred) ** 2)) / ss_tot)

    if subset_sizes is None:
        ks = sorted({1, max(1, c_tot // 4), max(1, c_tot // 2), c_tot})
    else:
        ks = sorted({int(k) for k in subset_sizes if 1 <= int(k) <= c_tot})
        if not ks:
            raise ValueError("subset_sizes must contain integers in [1, C]")

    # Greedy max-min distance diversity order on training channels
    ch_norms = X_tr / np.clip(np.linalg.norm(X_tr, axis=0, keepdims=True), 1e-9, None)
    div_order = [0]
    rem = set(range(1, c_tot))
    while rem:
        best_c = max(
            sorted(rem),
            key=lambda j: min(float(np.linalg.norm(ch_norms[:, j] - ch_norms[:, s])) for s in div_order),
        )
        div_order.append(best_c)
        rem.remove(best_c)

    rng = np.random.default_rng(rng_seed)
    single_r2 = float(np.mean([_eval_cols([j]) for j in range(c_tot)]))
    full_r2 = _eval_cols(list(range(c_tot)))

    rand_scores: list[float] = []
    contig_scores: list[float] = []
    div_scores: list[float] = []
    for k in ks:
        if k == c_tot:
            rand_scores.append(full_r2)
            contig_scores.append(full_r2)
            div_scores.append(full_r2)
        else:
            r_list = [_eval_cols(rng.choice(c_tot, size=k, replace=False).tolist()) for _ in range(n_draws)]
            rand_scores.append(float(np.mean(r_list)))
            c_list = [_eval_cols([((start + idx) % c_tot) for idx in range(k)]) for start in range(min(c_tot, n_draws))]
            contig_scores.append(float(np.mean(c_list)))
            div_scores.append(_eval_cols(div_order[:k]))

    return DistributedPopulationRecoveryResult(
        subset_sizes_k=tuple(ks),
        random_subset_r2=tuple(rand_scores),
        contiguous_subset_r2=tuple(contig_scores),
        diversity_subset_r2=tuple(div_scores),
        single_channel_mean_r2=single_r2,
        full_population_r2=full_r2,
        distributed_synergy_gain=float(full_r2 - single_r2),
    )


@dataclass(frozen=True)
class RetainedWeightInversionResult:
    """EN-ALG-38 (Math02-A): Generating-polynomial coefficient inversion under declared masking."""

    degree_d: int
    recovered_coefficients: tuple[float, ...]
    max_fit_residual: float
    vandermonde_condition_number: float
    polynomial_design_adequate: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-38",
            "degree_d": self.degree_d,
            "recovered_coefficients": list(self.recovered_coefficients),
            "max_fit_residual": self.max_fit_residual,
            "vandermonde_condition_number": self.vandermonde_condition_number,
            "polynomial_design_adequate": self.polynomial_design_adequate,
            "bar_increment": self.bar_increment,
        }


def retained_weight_inversion(
    retention_rates_z: np.ndarray,
    evaluated_polynomial_g: np.ndarray,
    *,
    degree: int,
    residual_tolerance: float = 1e-3,
) -> RetainedWeightInversionResult:
    """EN-ALG-38 (Math02-A): Recover a_0..a_d from G(z) = sum_{k=0}^d a_k z^k with adequacy guard."""
    z = np.asarray(retention_rates_z, dtype=float).reshape(-1)
    g = np.asarray(evaluated_polynomial_g, dtype=float).reshape(-1)
    if z.size != g.size or degree < 1 or z.size < degree + 1:
        raise ValueError("Require matching z and g with len >= degree + 1 and degree >= 1")
    if not (np.isfinite(z).all() and np.isfinite(g).all()):
        raise ValueError("Non-finite retention rates or evaluations")

    V = np.vander(z, N=degree + 1, increasing=True)
    cond = float(np.linalg.cond(V))
    coeffs, _, _, _ = linalg.lstsq(V, g)
    resid = np.abs(g - (V @ coeffs))
    max_res = float(np.max(resid))

    return RetainedWeightInversionResult(
        degree_d=degree,
        recovered_coefficients=tuple(float(c) for c in coeffs),
        max_fit_residual=max_res,
        vandermonde_condition_number=cond,
        polynomial_design_adequate=(max_res <= residual_tolerance and cond < 1e8),
    )


@dataclass(frozen=True)
class TemporalInformationHalfLifeResult:
    """EN-ALG-39: Predictive gain half-life t_{1/2} with nonmonotonicity and censoring checks."""

    initial_gain: float
    first_crossing_half_life: float | None
    sustained_crossing_half_life: float | None
    nonmonotonic_rebound_max: float
    is_nonmonotonic: bool
    right_censored: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-39",
            "initial_gain": self.initial_gain,
            "first_crossing_half_life": self.first_crossing_half_life,
            "sustained_crossing_half_life": self.sustained_crossing_half_life,
            "nonmonotonic_rebound_max": self.nonmonotonic_rebound_max,
            "is_nonmonotonic": self.is_nonmonotonic,
            "right_censored": self.right_censored,
            "bar_increment": self.bar_increment,
        }


def temporal_information_half_life(
    lags_t: np.ndarray,
    scores_a: np.ndarray,
    *,
    baseline_score: float = 0.0,
    rebound_tol: float = 0.02,
) -> TemporalInformationHalfLifeResult:
    """EN-ALG-39: Compute first and sustained half-life crossings of G(t) = A(t) - A_baseline."""
    t_arr = np.asarray(lags_t, dtype=float).reshape(-1)
    a_arr = np.asarray(scores_a, dtype=float).reshape(-1)
    if t_arr.size < 2 or t_arr.size != a_arr.size or not (np.isfinite(t_arr).all() and np.isfinite(a_arr).all()):
        raise ValueError("lags_t and scores_a must be finite aligned arrays of length >= 2")

    order = np.argsort(t_arr)
    t_ord = t_arr[order]
    g_ord = a_arr[order] - float(baseline_score)
    g0 = float(g_ord[0])
    if g0 <= 0.0:
        return TemporalInformationHalfLifeResult(
            initial_gain=g0,
            first_crossing_half_life=None,
            sustained_crossing_half_life=None,
            nonmonotonic_rebound_max=0.0,
            is_nonmonotonic=False,
            right_censored=False,
        )

    half_target = 0.5 * g0
    below = np.flatnonzero(g_ord <= half_target)
    first_hl = float(t_ord[int(below[0])]) if below.size > 0 else None

    sustained_hl: float | None = None
    for idx in range(g_ord.size):
        if np.all(g_ord[idx:] <= half_target):
            sustained_hl = float(t_ord[idx])
            break

    diffs = g_ord[1:] - g_ord[:-1]
    rebound = float(max(0.0, float(np.max(diffs))))
    return TemporalInformationHalfLifeResult(
        initial_gain=g0,
        first_crossing_half_life=first_hl,
        sustained_crossing_half_life=sustained_hl,
        nonmonotonic_rebound_max=rebound,
        is_nonmonotonic=(rebound > rebound_tol * g0),
        right_censored=(first_hl is None),
    )


@dataclass(frozen=True)
class MultirateObservabilityGramianResult:
    """EN-ALG-40 (Em10-A + linear systems): Multirate observability Gramian diagnostics."""

    state_dim: int
    numerical_rank: int
    smallest_eigenvalue: float
    condition_number: float
    modality_trace_shares: dict[str, float]
    fully_observable: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-40",
            "state_dim": self.state_dim,
            "numerical_rank": self.numerical_rank,
            "smallest_eigenvalue": self.smallest_eigenvalue,
            "condition_number": self.condition_number,
            "modality_trace_shares": dict(self.modality_trace_shares),
            "fully_observable": self.fully_observable,
            "bar_increment": self.bar_increment,
        }


def multirate_observability_gramian(
    A_dynamics: np.ndarray,
    modality_C: Mapping[str, np.ndarray],
    modality_schedules: Mapping[str, Sequence[int]],
    *,
    modality_noise_cov: Mapping[str, np.ndarray] | None = None,
    rtol: float = 1e-10,
) -> MultirateObservabilityGramianResult:
    """EN-ALG-40: Build W_o = sum_m sum_{t in T_m} (A^t)^T C_m^T R_m^{-1} C_m A^t."""
    A = np.asarray(A_dynamics, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0 or not np.isfinite(A).all():
        raise ValueError("A_dynamics must be a finite non-empty square matrix")
    d = A.shape[0]
    if not modality_C:
        raise ValueError("modality_C must contain at least one modality")

    max_t = 0
    for m_name, sched in modality_schedules.items():
        if m_name not in modality_C:
            raise KeyError(f"Schedule supplied for unknown modality {m_name!r}")
        for t in sched:
            if int(t) < 0:
                raise ValueError("Observation step times must be non-negative integers")
            if int(t) > max_t:
                max_t = int(t)

    powers = [np.eye(d, dtype=float)]
    for _ in range(max_t):
        powers.append(powers[-1] @ A)

    W_total = np.zeros((d, d), dtype=float)
    mod_traces: dict[str, float] = {}
    for m_name, C_raw in modality_C.items():
        C_m = np.asarray(C_raw, dtype=float)
        if C_m.ndim == 1:
            C_m = C_m.reshape(1, -1)
        if C_m.shape[1] != d or not np.isfinite(C_m).all():
            raise ValueError(f"Invalid measurement matrix C for {m_name!r}")
        if modality_noise_cov is not None and m_name in modality_noise_cov:
            R_m = np.asarray(modality_noise_cov[m_name], dtype=float)
            R_inv = linalg.inv(R_m)
        else:
            R_inv = np.eye(C_m.shape[0], dtype=float)

        info_m = C_m.T @ R_inv @ C_m
        sched = modality_schedules[m_name] if m_name in modality_schedules else ()
        W_m = np.zeros((d, d), dtype=float)
        for t in sched:
            At = powers[int(t)]
            W_m = W_m + (At.T @ info_m @ At)
        W_total = W_total + W_m
        mod_traces[m_name] = float(np.trace(W_m))

    W_sym = 0.5 * (W_total + W_total.T)
    eigs = np.clip(linalg.eigvalsh(W_sym), 0.0, None)
    max_eig = float(np.max(eigs))
    min_eig = float(np.min(eigs))
    cutoff = rtol * max(max_eig, 1e-15)
    rank = int(np.count_nonzero(eigs > cutoff))
    cond = (max_eig / min_eig) if min_eig > 1e-15 else float("inf")
    cond_clean = cond if math.isfinite(cond) else 1e16
    tot_tr = sum(mod_traces.values())
    shares = {k: (v / tot_tr if tot_tr > 1e-18 else 0.0) for k, v in mod_traces.items()}

    return MultirateObservabilityGramianResult(
        state_dim=d,
        numerical_rank=rank,
        smallest_eigenvalue=min_eig,
        condition_number=cond_clean,
        modality_trace_shares=shares,
        fully_observable=(rank == d),
    )
