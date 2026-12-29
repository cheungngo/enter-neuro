"""EN-ALG-17..21: Ville E-Process, ABBA Drift, Fannes-Audenaert/Petz, Host Cone, Pruning Fragility.

Documentary inspiration: Cortical register card (0/3), Math07-A, Dual-Ledger-DM-Mind-A/B/Obs-A/Obs-B,
Dual-Ledger-Host-Transfer-A, Dual-Ledger-Identifiability-A, Psy01-A..Psy03-A
(ANALOGY_DECLARED, is_premise = False, host_c_created = False, cortical_register_bar = "0/3").
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg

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
class VilleEProcessReport:
    algorithm_id: str
    n_steps: int
    terminal_e_value: NeuroLifted[float]
    running_max_e_value: NeuroLifted[float]
    anytime_valid_p_bound: NeuroLifted[float]
    freedman_tail_probability: NeuroLifted[float]
    rejects_null_at_alpha: bool
    cortical_register_bar: str = "0/3"
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "n_steps": self.n_steps,
            "terminal_e_value": self.terminal_e_value.to_serializable(),
            "running_max_e_value": self.running_max_e_value.to_serializable(),
            "anytime_valid_p_bound": self.anytime_valid_p_bound.to_serializable(),
            "freedman_tail_probability": self.freedman_tail_probability.to_serializable(),
            "rejects_null_at_alpha": self.rejects_null_at_alpha,
            "cortical_register_bar": self.cortical_register_bar,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class ABBADriftCancellationReport:
    algorithm_id: str
    n_quartets: int
    abba_effect_estimate: NeuroLifted[float]
    abba_standard_error: NeuroLifted[float]
    naive_unbalanced_bias_delta: NeuroLifted[float]
    o2_reflection_parity_residual: NeuroLifted[float]
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "n_quartets": self.n_quartets,
            "abba_effect_estimate": self.abba_effect_estimate.to_serializable(),
            "abba_standard_error": self.abba_standard_error.to_serializable(),
            "naive_unbalanced_bias_delta": self.naive_unbalanced_bias_delta.to_serializable(),
            "o2_reflection_parity_residual": self.o2_reflection_parity_residual.to_serializable(),
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class FannesAudenaertPetzReport:
    algorithm_id: str
    support_dimension_d: int
    trace_distance_t: NeuroLifted[float]
    empirical_entropy_diff_bits: NeuroLifted[float]
    sharp_fannes_audenaert_bound_bits: NeuroLifted[float]
    classical_bhattacharyya_petz_floor: NeuroLifted[float]
    continuity_inequality_satisfied: bool
    cortical_register_bar: str = "0/3"
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "support_dimension_d": self.support_dimension_d,
            "trace_distance_t": self.trace_distance_t.to_serializable(),
            "empirical_entropy_diff_bits": self.empirical_entropy_diff_bits.to_serializable(),
            "sharp_fannes_audenaert_bound_bits": self.sharp_fannes_audenaert_bound_bits.to_serializable(),
            "classical_bhattacharyya_petz_floor": self.classical_bhattacharyya_petz_floor.to_serializable(),
            "continuity_inequality_satisfied": self.continuity_inequality_satisfied,
            "cortical_register_bar": self.cortical_register_bar,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class HostConeTransferReport:
    algorithm_id: str
    disformal_shift_min_eig: NeuroLifted[float]
    host_b_to_host_a_transfer_r2: NeuroLifted[float]
    max_spatial_drift_eig: NeuroLifted[float]
    causal_cone_inclusion_valid: bool
    host_c_created: bool = False
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "disformal_shift_min_eig": self.disformal_shift_min_eig.to_serializable(),
            "host_b_to_host_a_transfer_r2": self.host_b_to_host_a_transfer_r2.to_serializable(),
            "max_spatial_drift_eig": self.max_spatial_drift_eig.to_serializable(),
            "causal_cone_inclusion_valid": self.causal_cone_inclusion_valid,
            "host_c_created": self.host_c_created,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class PrunedSubnetworkFragilityReport:
    algorithm_id: str
    prune_fraction: float
    retained_task_selectivity: NeuroLifted[float]
    cue_conflict_fragility_index: NeuroLifted[float]
    minimal_repair_rank_budget: int
    fragility_regime: str
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "prune_fraction": self.prune_fraction,
            "retained_task_selectivity": self.retained_task_selectivity.to_serializable(),
            "cue_conflict_fragility_index": self.cue_conflict_fragility_index.to_serializable(),
            "minimal_repair_rank_budget": self.minimal_repair_rank_budget,
            "fragility_regime": self.fragility_regime,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


def ville_anytime_valid_eprocess(
    bounded_increments: np.ndarray,
    *,
    alpha: float = 0.05,
    increment_bound_b: float = 1.0,
    claim_id: str = "EN-ALG-17",
) -> NeuroResult[VilleEProcessReport]:
    """EN-ALG-17 (Cortical register conditional math / Math07-A): Ville e-process & Freedman bound.

    `bounded_increments` are zero-mean null martingale differences in `[-B, +B]`. Uses
    pre-visible predictable plug-in betting fractions `lambda_t` in `[-0.5/B, +0.5/B]`
    so `1 + lambda_t * X_t >= 0.5 > 0` is strictly positive and `P_0(sup_t E_t >= 1/alpha) <= alpha`.
    """
    if not (0.0 < alpha < 1.0) or increment_bound_b <= 0.0:
        raise ValueError("Require alpha in (0, 1) and increment_bound_b > 0.")
    x = np.asarray(bounded_increments, dtype=np.float64).reshape(-1)

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.ville_anytime_valid_eprocess",
        claim_id=claim_id,
        params={"n": x.size, "alpha": alpha, "B": increment_bound_b},
        input_digests={"x": sha256_array(x)},
        backend_mode="VILLE_FREEDMAN_MARTINGALE",
    )

    if x.size < 4 or not np.all(np.isfinite(x)):
        miss = NeuroLifted.missing(
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES if x.size < 4 else NeuroMissingReason.NON_FINITE
        )
        return NeuroResult(
            value=VilleEProcessReport("EN-ALG-17", x.size, miss, miss, miss, miss, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Quarantined increments."),),
            provenance=prov,
        )

    clipped = np.clip(x, -increment_bound_b, increment_bound_b)
    log_e = 0.0
    max_log_e = 0.0
    sum_x = 0.0
    sum_v = 0.0
    cap_lam = 0.5 / increment_bound_b

    for t in range(clipped.size):
        if t == 0:
            lam_t = 0.0
            pred_var = increment_bound_b * increment_bound_b * 0.25
        else:
            prev = clipped[:t]
            mu_prev = float(np.mean(prev))
            v_prev = float(np.var(prev)) + (increment_bound_b * increment_bound_b / float(t + 4))
            lam_t = max(-cap_lam, min(cap_lam, mu_prev / v_prev))
            pred_var = float(np.var(prev)) if t >= 2 else (increment_bound_b * increment_bound_b * 0.25)

        factor = 1.0 + lam_t * float(clipped[t])
        log_e += math.log(max(factor, 1e-12))
        if log_e > max_log_e:
            max_log_e = log_e
        sum_x += float(clipped[t])
        sum_v += max(pred_var, 1e-12)

    term_e = float(math.exp(min(log_e, 60.0)))
    run_max_e = float(math.exp(min(max_log_e, 60.0)))
    p_anytime = min(1.0, 1.0 / max(run_max_e, 1.0))

    # Math07-A predictable-variance Freedman two-sided tail bound
    s_abs = abs(sum_x)
    denom_f = sum_v + (increment_bound_b * s_abs / 3.0)
    freedman_p = min(1.0, 2.0 * math.exp(-(s_abs * s_abs) / (2.0 * max(denom_f, 1e-12))))

    return NeuroResult(
        value=VilleEProcessReport(
            algorithm_id="EN-ALG-17",
            n_steps=int(clipped.size),
            terminal_e_value=NeuroLifted.of(term_e),
            running_max_e_value=NeuroLifted.of(run_max_e),
            anytime_valid_p_bound=NeuroLifted.of(p_anytime),
            freedman_tail_probability=NeuroLifted.of(freedman_p),
            rejects_null_at_alpha=(run_max_e >= (1.0 / alpha)),
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Ville e-process & Freedman bound."),),
        provenance=prov,
    )


def abba_constant_linear_drift_cancellation(
    abba_quartet_measurements: np.ndarray,
    *,
    claim_id: str = "EN-ALG-18",
) -> NeuroResult[ABBADriftCancellationReport]:
    """EN-ALG-18 (Dual-Ledger-DM-Mind-Obs-A/B): Exact ABBA constant+linear drift cancellation.

    `abba_quartet_measurements` has shape `[K, 4]` where each row records `[A(t0), B(t1), B(t2), A(t3)]`
    at equally spaced steps inside quartet `k`. The contrast `(-y0 + y1 + y2 - y3) / 2` cancels
    both constant baseline `c_k` and linear slope `m_k * t` identically (`-0 + 1 + 2 - 3 == 0`).
    """
    Q = np.asarray(abba_quartet_measurements, dtype=np.float64)
    if Q.ndim != 2 or Q.shape[1] != 4:
        raise ValueError("abba_quartet_measurements must have shape [K, 4] ordered [A, B, B, A].")

    k_cnt = Q.shape[0]
    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.abba_constant_linear_drift_cancellation",
        claim_id=claim_id,
        params={"n_quartets": k_cnt},
        input_digests={"Q": sha256_array(Q)},
        backend_mode="MIND_OBS_B_ABBA_METROLOGY",
    )

    if k_cnt < 2 or not np.all(np.isfinite(Q)):
        miss = NeuroLifted.missing(
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES if k_cnt < 2 else NeuroMissingReason.NON_FINITE
        )
        return NeuroResult(
            value=ABBADriftCancellationReport("EN-ALG-18", k_cnt, miss, miss, miss, miss),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Quarantined ABBA quartets."),),
            provenance=prov,
        )

    contrasts = 0.5 * (-Q[:, 0] + Q[:, 1] + Q[:, 2] - Q[:, 3])
    est = float(np.mean(contrasts))
    sd = float(np.std(contrasts, ddof=1))
    se_val = sd / math.sqrt(float(k_cnt))
    se_lifted = (
        NeuroLifted.of(se_val)
        if se_val > 0.0
        else NeuroLifted.missing(NeuroMissingReason.ZERO_STANDARD_ERROR)
    )

    # Naive AB contrast (y1 - y0) suffers +1*slope linear drift bias
    naive_ab = float(np.mean(Q[:, 1] - Q[:, 0]))
    bias_delta = naive_ab - est

    # Mind-Obs-A O(2) time-reversal reflection parity check: Quartet vs reversed [A3, B2, B1, A0]
    # Antisymmetric drift residual (-y0 - y1 + y2 + y3) / 2 estimates pure linear drift slope
    parity_res = float(np.mean(0.5 * (-Q[:, 0] - Q[:, 1] + Q[:, 2] + Q[:, 3])))

    return NeuroResult(
        value=ABBADriftCancellationReport(
            algorithm_id="EN-ALG-18",
            n_quartets=k_cnt,
            abba_effect_estimate=NeuroLifted.of(est),
            abba_standard_error=se_lifted,
            naive_unbalanced_bias_delta=NeuroLifted.of(bias_delta),
            o2_reflection_parity_residual=NeuroLifted.of(parity_res),
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Mind-Obs-B ABBA drift metrology."),),
        provenance=prov,
    )


def _binary_entropy_bits(x: float) -> float:
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))


def fannes_audenaert_petz_continuity_bound(
    prob_dist_p: np.ndarray,
    prob_dist_q: np.ndarray,
    *,
    claim_id: str = "EN-ALG-19",
) -> NeuroResult[FannesAudenaertPetzReport]:
    """EN-ALG-19 (Cortical register conditional math / Em12-B): Sharp Fannes-Audenaert & Petz floor."""
    p_raw = np.asarray(prob_dist_p, dtype=np.float64).reshape(-1)
    q_raw = np.asarray(prob_dist_q, dtype=np.float64).reshape(-1)
    if p_raw.size != q_raw.size or p_raw.size < 2:
        raise ValueError("prob_dist_p and prob_dist_q must have equal length >= 2.")

    d = int(p_raw.size)
    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.fannes_audenaert_petz_continuity_bound",
        claim_id=claim_id,
        params={"d": d},
        input_digests={"p": sha256_array(p_raw), "q": sha256_array(q_raw)},
        backend_mode="FANNES_AUDENAERT_PETZ",
    )

    if (
        not (np.all(np.isfinite(p_raw)) and np.all(np.isfinite(q_raw)))
        or np.any(p_raw < 0.0)
        or np.any(q_raw < 0.0)
        or float(np.sum(p_raw)) <= 0.0
        or float(np.sum(q_raw)) <= 0.0
    ):
        miss = NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)
        return NeuroResult(
            value=FannesAudenaertPetzReport("EN-ALG-19", d, miss, miss, miss, miss, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Invalid probability simplex."),),
            provenance=prov,
        )

    p = p_raw / float(np.sum(p_raw))
    q = q_raw / float(np.sum(q_raw))

    t_dist = 0.5 * float(np.sum(np.abs(p - q)))
    p_pos = p[p > 0.0]
    q_pos = q[q > 0.0]
    h_p = -float(np.sum(p_pos * np.log2(p_pos)))
    h_q = -float(np.sum(q_pos * np.log2(q_pos)))
    emp_diff = abs(h_p - h_q)

    # Sharp Audenaert (2007) bound: for T <= 1 - 1/d, T*log2(d-1) + h2(T); above 1 - 1/d, log2(d)
    if t_dist <= 1.0 - (1.0 / float(d)):
        fa_bound = t_dist * math.log2(float(d - 1)) + _binary_entropy_bits(t_dist)
    else:
        fa_bound = math.log2(float(d))

    # Classical Petz / Bhattacharyya recovery fidelity floor BC(p, q)^2 = (sum sqrt(p_i q_i))^2 >= (1 - T)^2
    bc_fid = float(np.sum(np.sqrt(p * q))) ** 2

    return NeuroResult(
        value=FannesAudenaertPetzReport(
            algorithm_id="EN-ALG-19",
            support_dimension_d=d,
            trace_distance_t=NeuroLifted.of(t_dist),
            empirical_entropy_diff_bits=NeuroLifted.of(emp_diff),
            sharp_fannes_audenaert_bound_bits=NeuroLifted.of(fa_bound),
            classical_bhattacharyya_petz_floor=NeuroLifted.of(bc_fid),
            continuity_inequality_satisfied=(emp_diff <= fa_bound + 1e-9),
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Fannes-Audenaert & Petz audit."),),
        provenance=prov,
    )


def disformal_host_cone_transfer_audit(
    host_b_invasive_features: np.ndarray,
    host_a_noninvasive_features: np.ndarray,
    *,
    claim_id: str = "EN-ALG-20",
) -> NeuroResult[HostConeTransferReport]:
    """EN-ALG-20 (Dual-Ledger-Host-Transfer-A / Identifiability-A): Host-B -> Host-A transfer without Host C.

    Audits one-way linear report transfer `Y_A ~ X_B W` from rich/invasive `Host B`
    (e.g. macaque spikes or human iEEG) onto coarse/non-invasive `Host A` (scalp EEG/fMRI),
    checking disformal Gram inclusion `G_B - G_A >= 0` (`B >= 0`) and spatial drift eigenvalues,
    while permanently enforcing `host_c_created = False`.
    """
    Xb = np.asarray(host_b_invasive_features, dtype=np.float64)
    Xa = np.asarray(host_a_noninvasive_features, dtype=np.float64)
    if Xb.ndim != 2 or Xa.ndim != 2 or Xb.shape[0] != Xa.shape[0]:
        raise ValueError("Host-B and Host-A feature matrices must be 2D with matching sample rows.")

    n = Xb.shape[0]
    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.disformal_host_cone_transfer_audit",
        claim_id=claim_id,
        params={"n": n, "dim_b": Xb.shape[1], "dim_a": Xa.shape[1]},
        input_digests={"Xb": sha256_array(Xb), "Xa": sha256_array(Xa)},
        backend_mode="HOST_B_TO_HOST_A_NO_HOST_C",
    )

    if n < 6 or not (np.all(np.isfinite(Xb)) and np.all(np.isfinite(Xa))):
        miss = NeuroLifted.missing(
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES if n < 6 else NeuroMissingReason.NON_FINITE
        )
        return NeuroResult(
            value=HostConeTransferReport("EN-ALG-20", miss, miss, miss, False, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Quarantined host features."),),
            provenance=prov,
        )

    Xb_c = Xb - np.mean(Xb, axis=0, keepdims=True)
    Xa_c = Xa - np.mean(Xa, axis=0, keepdims=True)
    nb = float(linalg.norm(Xb_c, ord="fro"))
    na = float(linalg.norm(Xa_c, ord="fro"))
    if nb <= 1e-18 or na <= 1e-18:
        miss = NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)
        return NeuroResult(
            value=HostConeTransferReport("EN-ALG-20", miss, miss, miss, False, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Zero-variance host matrix."),),
            provenance=prov,
        )

    # Normalized sample-space Gram cones K_B, K_A
    Kb = (Xb_c @ Xb_c.T) / (nb * nb)
    Ka = (Xa_c @ Xa_c.T) / (na * na)
    # Disformal cone difference delta_K = Kb - c*Ka at optimal trace scale
    tr_ka2 = float(np.sum(Ka * Ka))
    scale_c = float(np.sum(Kb * Ka) / tr_ka2) if tr_ka2 > 1e-18 else 1.0
    diff_eigs = linalg.eigvalsh(Kb - max(scale_c, 0.0) * Ka)
    min_disformal = float(np.min(diff_eigs))
    max_drift = float(np.max(np.abs(linalg.eigvalsh(Kb - Ka))))

    # Ridge-stabilized one-way Host-B -> Host-A report transfer R^2
    reg = 1e-4 * np.eye(Xb_c.shape[1], dtype=np.float64)
    W = linalg.solve(Xb_c.T @ Xb_c + reg, Xb_c.T @ Xa_c, assume_a="pos")
    pred_a = Xb_c @ W
    r2_trans = max(0.0, 1.0 - float(np.sum((Xa_c - pred_a) ** 2)) / (na * na))
    cone_ok = (min_disformal >= -0.05) and (r2_trans >= 0.50)

    return NeuroResult(
        value=HostConeTransferReport(
            algorithm_id="EN-ALG-20",
            disformal_shift_min_eig=NeuroLifted.of(min_disformal),
            host_b_to_host_a_transfer_r2=NeuroLifted.of(r2_trans),
            max_spatial_drift_eig=NeuroLifted.of(max_drift),
            causal_cone_inclusion_valid=cone_ok,
            host_c_created=False,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Host-B->Host-A transfer (Host C rejected)."),),
        provenance=prov,
    )


def pruned_subnetwork_cue_fragility_audit(
    coupling_weights: np.ndarray,
    cue_vector_primary: np.ndarray,
    cue_vector_conflicting: np.ndarray,
    *,
    prune_fraction: float = 0.50,
    repair_target_selectivity: float = 0.85,
    claim_id: str = "EN-ALG-21",
) -> NeuroResult[PrunedSubnetworkFragilityReport]:
    """EN-ALG-21 (Psy01-A / Psy02-B / Psy03-A): Phased magnitude pruning fragility & repair budget."""
    if not (0.0 <= prune_fraction < 1.0):
        raise ValueError("prune_fraction must lie in [0, 1).")
    W = np.asarray(coupling_weights, dtype=np.float64)
    c1 = np.asarray(cue_vector_primary, dtype=np.float64).reshape(-1)
    c2 = np.asarray(cue_vector_conflicting, dtype=np.float64).reshape(-1)
    if W.ndim != 2 or W.shape[1] != c1.size or c1.size != c2.size:
        raise ValueError("coupling_weights [M, D] and cue vectors [D] must align.")

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.pruned_subnetwork_cue_fragility_audit",
        claim_id=claim_id,
        params={"prune_fraction": prune_fraction, "shape": list(W.shape)},
        input_digests={"W": sha256_array(W), "c1": sha256_array(c1), "c2": sha256_array(c2)},
        backend_mode="PSY01A_PSY03A_PRUNING",
    )

    if not (np.all(np.isfinite(W)) and np.all(np.isfinite(c1)) and np.all(np.isfinite(c2))):
        miss = NeuroLifted.missing(NeuroMissingReason.NON_FINITE)
        return NeuroResult(
            value=PrunedSubnetworkFragilityReport("EN-ALG-21", prune_fraction, miss, miss, 0, "QUARANTINED"),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Non-finite pruning matrices."),),
            provenance=prov,
        )

    # Task-gated ReLU responses before vs after phased magnitude pruning
    r1_full = np.maximum(0.0, W @ c1)
    n_full = float(linalg.norm(r1_full))
    if n_full <= 1e-18:
        miss = NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)
        return NeuroResult(
            value=PrunedSubnetworkFragilityReport("EN-ALG-21", prune_fraction, miss, miss, 0, "DEAD_RELU"),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Zero primary ReLU activation."),),
            provenance=prov,
        )

    abs_flat = np.abs(W).reshape(-1)
    thresh = float(np.quantile(abs_flat, prune_fraction)) if prune_fraction > 0.0 else -1.0
    W_pruned = np.where(np.abs(W) >= thresh, W, 0.0)

    r1_pruned = np.maximum(0.0, W_pruned @ c1)
    r2_pruned = np.maximum(0.0, W_pruned @ c2)
    n1_p = float(linalg.norm(r1_pruned))
    n2_p = float(linalg.norm(r2_pruned))

    selectivity = float(np.dot(r1_full, r1_pruned) / (n_full * max(n1_p, 1e-12))) if n1_p > 1e-15 else 0.0
    # Psy01-A cue-obstruction fragility: conflicting-cue interference relative to retained primary norm
    fragility = float(n2_p / max(n1_p + n2_p, 1e-12))

    # Psy03-A low-rank structural repair budget: minimum SVD modes of (W - W_pruned) to restore selectivity
    delta_W = W - W_pruned
    u, s, vt = linalg.svd(delta_W, full_matrices=False)
    repair_rank = 0
    cur_sel = selectivity
    while cur_sel < repair_target_selectivity and repair_rank < s.size:
        repair_rank += 1
        W_rep = W_pruned + (u[:, :repair_rank] * s[:repair_rank]) @ vt[:repair_rank, :]
        r_rep = np.maximum(0.0, W_rep @ c1)
        nr = float(linalg.norm(r_rep))
        cur_sel = float(np.dot(r1_full, r_rep) / (n_full * max(nr, 1e-12))) if nr > 1e-15 else 0.0

    if selectivity >= 0.85 and fragility <= 0.35:
        regime = "STABLE_SELECTIVE_SUBNETWORK"
    elif selectivity >= 0.50:
        regime = "CUE_CONFLICT_FRAGILE_TRANSITION"
    else:
        regime = "COLLAPSED_REQUIRES_PSY03_REPAIR"

    return NeuroResult(
        value=PrunedSubnetworkFragilityReport(
            algorithm_id="EN-ALG-21",
            prune_fraction=prune_fraction,
            retained_task_selectivity=NeuroLifted.of(selectivity),
            cue_conflict_fragility_index=NeuroLifted.of(fragility),
            minimal_repair_rank_budget=repair_rank,
            fragility_regime=regime,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Psy01-A / Psy03-A pruning fragility."),),
        provenance=prov,
    )
