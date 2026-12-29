"""EN-ALG-13..16: Schoenberg Gram Embeddability, Hankel Echo Poles, Schur Fisher, Dyadic Residue.

Documentary inspiration: Math06-B, Em08-A/C, Em09-A/C, Em13-A, En10-QFI-A,
Dual-Ledger-Smoothing-Residue-A, Prob02-B (ANALOGY_DECLARED, is_premise = False, BAR_INCREMENT = 0).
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
class SchoenbergEuclideanReport:
    algorithm_id: str
    n_points: int
    min_gram_eigenvalue: NeuroLifted[float]
    negative_spectral_energy_fraction: NeuroLifted[float]
    unknown_frame_null_count: int
    is_euclidean_psd: bool
    within_half_noise_bound: bool
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "n_points": self.n_points,
            "min_gram_eigenvalue": self.min_gram_eigenvalue.to_serializable(),
            "negative_spectral_energy_fraction": self.negative_spectral_energy_fraction.to_serializable(),
            "unknown_frame_null_count": self.unknown_frame_null_count,
            "is_euclidean_psd": self.is_euclidean_psd,
            "within_half_noise_bound": self.within_half_noise_bound,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class HankelEchoRecoveryReport:
    algorithm_id: str
    n_modes_q: int
    recovered_frequencies_hz: tuple[float, ...]
    recovered_damping_rates: tuple[float, ...]
    pencil_condition_number: NeuroLifted[float]
    cubic_holder_stability_radius: NeuroLifted[float]
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "n_modes_q": self.n_modes_q,
            "recovered_frequencies_hz": list(self.recovered_frequencies_hz),
            "recovered_damping_rates": list(self.recovered_damping_rates),
            "pencil_condition_number": self.pencil_condition_number.to_serializable(),
            "cubic_holder_stability_radius": self.cubic_holder_stability_radius.to_serializable(),
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class ProjectedFisherSchurReport:
    algorithm_id: str
    min_projected_fisher_eig: NeuroLifted[float]
    trace_projected_fisher: NeuroLifted[float]
    nuisance_attenuation_fraction: NeuroLifted[float]
    fresh_mixture_qfi_ceiling: NeuroLifted[float]
    fisher_blind_to_target: bool
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "min_projected_fisher_eig": self.min_projected_fisher_eig.to_serializable(),
            "trace_projected_fisher": self.trace_projected_fisher.to_serializable(),
            "nuisance_attenuation_fraction": self.nuisance_attenuation_fraction.to_serializable(),
            "fresh_mixture_qfi_ceiling": self.fresh_mixture_qfi_ceiling.to_serializable(),
            "fisher_blind_to_target": self.fisher_blind_to_target,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class DyadicSmoothingResidueReport:
    algorithm_id: str
    n_dyadic_scales: int
    dyadic_l2_differences: tuple[float, ...]
    scaling_decay_exponent: NeuroLifted[float]
    core_topological_residue: NeuroLifted[float]
    projective_limit_gluing_valid: bool
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "n_dyadic_scales": self.n_dyadic_scales,
            "dyadic_l2_differences": list(self.dyadic_l2_differences),
            "scaling_decay_exponent": self.scaling_decay_exponent.to_serializable(),
            "core_topological_residue": self.core_topological_residue.to_serializable(),
            "projective_limit_gluing_valid": self.projective_limit_gluing_valid,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


def schoenberg_euclidean_gram_embeddability(
    dissimilarity_matrix: np.ndarray,
    *,
    intrinsic_dim_n: int = 3,
    psd_tol: float = 1e-9,
    claim_id: str = "EN-ALG-13",
) -> NeuroResult[SchoenbergEuclideanReport]:
    """EN-ALG-13 (Math06-B / Em08-C / EM-C02): Hollow RDM Schoenberg PSD audit & frame null count."""
    D = np.asarray(dissimilarity_matrix, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or D.shape[0] < 3 or intrinsic_dim_n < 1:
        raise ValueError("dissimilarity_matrix must be square [m >= 3, m] and intrinsic_dim_n >= 1.")

    m = D.shape[0]
    # Em08-C: in n dimensions the unknown-frame gauge null count is (n(n+1)/2 - 1) + 1 scale = n(n+1)/2
    null_count = int((intrinsic_dim_n * (intrinsic_dim_n + 1)) // 2)

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.schoenberg_euclidean_gram_embeddability",
        claim_id=claim_id,
        params={"m": m, "intrinsic_dim_n": intrinsic_dim_n},
        input_digests={"D": sha256_array(D)},
        backend_mode="MATH06B_SCHOENBERG_GRAM",
    )

    if not np.all(np.isfinite(D)):
        miss = NeuroLifted.missing(NeuroMissingReason.NON_FINITE)
        return NeuroResult(
            value=SchoenbergEuclideanReport("EN-ALG-13", m, miss, miss, null_count, False, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Non-finite RDM."),),
            provenance=prov,
        )

    sym_d = 0.5 * (D + D.T)
    np.fill_diagonal(sym_d, 0.0)
    H = np.eye(m, dtype=np.float64) - (np.ones((m, m), dtype=np.float64) / float(m))
    G = -0.5 * (H @ (sym_d * sym_d) @ H)
    eigs = linalg.eigvalsh(G)
    min_eig = float(np.min(eigs))
    tot_abs = float(np.sum(np.abs(eigs)))
    neg_frac = float(np.sum(np.abs(eigs[eigs < 0.0])) / tot_abs) if tot_abs > 1e-18 else 0.0

    is_psd = min_eig >= -psd_tol
    within_half = abs(min(0.0, min_eig)) <= 0.5

    return NeuroResult(
        value=SchoenbergEuclideanReport(
            algorithm_id="EN-ALG-13",
            n_points=m,
            min_gram_eigenvalue=NeuroLifted.of(min_eig),
            negative_spectral_energy_fraction=NeuroLifted.of(neg_frac),
            unknown_frame_null_count=null_count,
            is_euclidean_psd=is_psd,
            within_half_noise_bound=within_half,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Math06-B / Em08-C Euclidean RDM check."),),
        provenance=prov,
    )


def multimode_hankel_echo_recovery(
    signal_1d: np.ndarray,
    *,
    fs: float,
    n_modes_q: int = 2,
    perturbation_epsilon: float = 1e-3,
    claim_id: str = "EN-ALG-14",
) -> NeuroResult[HankelEchoRecoveryReport]:
    """EN-ALG-14 (Em08-A / EM-C03): SVD matrix-pencil Hankel pole extraction & cubic Holder radius."""
    y = np.asarray(signal_1d, dtype=np.float64).reshape(-1)
    if fs <= 0.0 or n_modes_q < 1 or perturbation_epsilon < 0.0:
        raise ValueError("Require fs > 0, n_modes_q >= 1, perturbation_epsilon >= 0.")

    rank_r = 2 * n_modes_q
    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.multimode_hankel_echo_recovery",
        claim_id=claim_id,
        params={"fs": fs, "n_modes_q": n_modes_q, "n": y.size},
        input_digests={"y": sha256_array(y)},
        backend_mode="EM08A_HANKEL_PENCIL",
    )

    if y.size < 3 * rank_r + 4 or not np.all(np.isfinite(y)) or float(np.std(y)) <= 1e-15:
        reason = (
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES
            if y.size < 3 * rank_r + 4
            else (
                NeuroMissingReason.NON_FINITE
                if not np.all(np.isfinite(y))
                else NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL
            )
        )
        miss = NeuroLifted.missing(reason)
        return NeuroResult(
            value=HankelEchoRecoveryReport("EN-ALG-14", n_modes_q, (), (), miss, miss),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Quarantined Hankel series."),),
            provenance=prov,
        )

    L = y.size // 2
    H_full = linalg.hankel(y[: y.size - L], y[y.size - L - 1 :])  # [N-L, L+1]
    H0 = H_full[:, :-1]
    H1 = H_full[:, 1:]

    u, s, vt = linalg.svd(H0, full_matrices=False)
    r_eff = min(rank_r, s.size)
    if s[r_eff - 1] <= 1e-14:
        miss = NeuroLifted.missing(NeuroMissingReason.RANK_DEFICIENT_DESIGN)
        return NeuroResult(
            value=HankelEchoRecoveryReport("EN-ALG-14", n_modes_q, (), (), miss, miss),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Rank-deficient Hankel matrix."),),
            provenance=prov,
        )

    u_r = u[:, :r_eff]
    s_r = s[:r_eff]
    vt_r = vt[:r_eff, :]
    # Reduced shift operator A = S_r^{-1} U_r^T H1 V_r
    A_shift = (1.0 / s_r)[:, None] * (u_r.T @ H1 @ vt_r.T)
    poles = linalg.eigvals(A_shift)

    # Keep upper half-plane (or positive angle) poles sorted by frequency
    pos_poles = sorted(
        [z for z in poles if np.imag(z) >= -1e-12],
        key=lambda z: abs(float(np.angle(z))),
    )[:n_modes_q]
    if not pos_poles:
        pos_poles = list(poles[:n_modes_q])

    freqs_hz = tuple(abs(float(np.angle(z))) * fs / (2.0 * math.pi) for z in pos_poles)
    dampings = tuple(float(-math.log(max(abs(z), 1e-12)) * fs) for z in pos_poles)
    cond = float(s_r[0] / s_r[-1])
    # Em08-A: cubic Holder rate O(epsilon^{1/3}) near singular echo coalescence
    holder_rad = float((perturbation_epsilon ** (1.0 / 3.0)) * math.pow(cond, 1.0 / 3.0))

    return NeuroResult(
        value=HankelEchoRecoveryReport(
            algorithm_id="EN-ALG-14",
            n_modes_q=n_modes_q,
            recovered_frequencies_hz=freqs_hz,
            recovered_damping_rates=dampings,
            pencil_condition_number=NeuroLifted.of(cond),
            cubic_holder_stability_radius=NeuroLifted.of(holder_rad),
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Em08-A Hankel echo tomography."),),
        provenance=prov,
    )


def projected_fisher_schur_uniqueness(
    jacobian_target: np.ndarray,
    jacobian_nuisance: np.ndarray,
    *,
    noise_variance: float = 1.0,
    mixture_weight_theta: float = 0.5,
    n_protocol_calls_q: int = 100,
    blind_tol: float = 1e-6,
    claim_id: str = "EN-ALG-15",
) -> NeuroResult[ProjectedFisherSchurReport]:
    """EN-ALG-15 (Em13-A / En10-QFI-A / EM-C09): Whitened Schur-complement Fisher & QFI ceiling."""
    Jt = np.asarray(jacobian_target, dtype=np.float64)
    Jn = np.asarray(jacobian_nuisance, dtype=np.float64)
    if Jt.ndim == 1:
        Jt = Jt.reshape(-1, 1)
    if Jn.ndim == 1:
        Jn = Jn.reshape(-1, 1)
    if Jt.shape[0] != Jn.shape[0] or noise_variance <= 0.0:
        raise ValueError("Jacobian row counts must match and noise_variance must be positive.")
    if not (0.0 < mixture_weight_theta < 1.0) or n_protocol_calls_q < 1:
        raise ValueError("Require mixture_weight_theta in (0, 1) and n_protocol_calls_q >= 1.")

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.projected_fisher_schur_uniqueness",
        claim_id=claim_id,
        params={"n_obs": Jt.shape[0], "p_target": Jt.shape[1], "p_nuisance": Jn.shape[1]},
        input_digests={"Jt": sha256_array(Jt), "Jn": sha256_array(Jn)},
        backend_mode="EM13A_SCHUR_FISHER",
    )

    if not (np.all(np.isfinite(Jt)) and np.all(np.isfinite(Jn))):
        miss = NeuroLifted.missing(NeuroMissingReason.NON_FINITE)
        return NeuroResult(
            value=ProjectedFisherSchurReport("EN-ALG-15", miss, miss, miss, miss, True),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Non-finite Jacobians."),),
            provenance=prov,
        )

    inv_var = 1.0 / noise_variance
    I_tt = inv_var * (Jt.T @ Jt)
    I_tn = inv_var * (Jt.T @ Jn)
    I_nn = inv_var * (Jn.T @ Jn)

    I_nn_pinv = linalg.pinv(I_nn)
    # Em13-A: Projected Fisher is the whitened Schur complement I_tt - I_tn I_nn^+ I_nt
    I_proj = 0.5 * ((I_tt - I_tn @ I_nn_pinv @ I_tn.T) + (I_tt - I_tn @ I_nn_pinv @ I_tn.T).T)
    eigs = linalg.eigvalsh(I_proj)
    min_eig = float(max(0.0, float(np.min(eigs))))
    tr_raw = float(np.trace(I_tt))
    tr_proj = float(max(0.0, float(np.trace(I_proj))))
    atten = ((tr_raw - tr_proj) / tr_raw) if tr_raw > 1e-18 else 1.0

    # En10-QFI-A: Q-call fresh-mixture Fisher ceiling Q / (theta * (1 - theta))
    qfi_ceiling = float(n_protocol_calls_q / (mixture_weight_theta * (1.0 - mixture_weight_theta)))
    blind = min_eig <= blind_tol

    return NeuroResult(
        value=ProjectedFisherSchurReport(
            algorithm_id="EN-ALG-15",
            min_projected_fisher_eig=NeuroLifted.of(min_eig),
            trace_projected_fisher=NeuroLifted.of(tr_proj),
            nuisance_attenuation_fraction=NeuroLifted.of(atten),
            fresh_mixture_qfi_ceiling=NeuroLifted.of(qfi_ceiling),
            fisher_blind_to_target=blind,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Em13-A / En10-QFI-A Schur Fisher."),),
        provenance=prov,
    )


def dyadic_multiscale_smoothing_residue(
    fine_scale_signal: np.ndarray,
    *,
    max_dyadic_levels: int = 4,
    claim_id: str = "EN-ALG-16",
) -> NeuroResult[DyadicSmoothingResidueReport]:
    """EN-ALG-16 (Dual-Ledger-Smoothing-Residue-A / Em09-A/C / EM-C04): Dyadic coarse-graining & gluing."""
    sig = np.asarray(fine_scale_signal, dtype=np.float64).reshape(-1)
    need_len = 2 ** (max_dyadic_levels + 1)
    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.dyadic_multiscale_smoothing_residue",
        claim_id=claim_id,
        params={"n": sig.size, "max_dyadic_levels": max_dyadic_levels},
        input_digests={"sig": sha256_array(sig)},
        backend_mode="DYADIC_SMOOTHING_RESIDUE",
    )

    if max_dyadic_levels < 2 or sig.size < need_len or not np.all(np.isfinite(sig)):
        reason = (
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES
            if sig.size < need_len
            else NeuroMissingReason.NON_FINITE
        )
        miss = NeuroLifted.missing(reason)
        return NeuroResult(
            value=DyadicSmoothingResidueReport("EN-ALG-16", 0, (), miss, miss, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Quarantined dyadic signal."),),
            provenance=prov,
        )

    # Truncate to exact dyadic multiple so Haar/boxcar upsampling aligns identically
    usable = (sig.size // need_len) * need_len
    base = sig[:usable]

    scales: list[np.ndarray] = [base]
    for lv in range(1, max_dyadic_levels + 1):
        block = 2 ** lv
        coarse = np.mean(base.reshape(-1, block), axis=1)
        upsampled = np.repeat(coarse, block)
        scales.append(upsampled)

    diffs: list[float] = []
    for lv in range(max_dyadic_levels):
        delta = scales[lv + 1] - scales[lv]
        diffs.append(float(np.sqrt(np.mean(delta * delta))))

    # Fit log2 decay exponent across positive dyadic differences: ||Delta_k||_2 ~ C * 2^{-alpha * k}
    pos_pairs = [(float(k), math.log2(d)) for k, d in enumerate(diffs) if d > 1e-15]
    if len(pos_pairs) >= 2:
        ks = np.asarray([p[0] for p in pos_pairs], dtype=np.float64)
        lgs = np.asarray([p[1] for p in pos_pairs], dtype=np.float64)
        # Step width h_k = 2^k grows with k, so Holder regularity ||Delta(h)|| ~ h^alpha gives slope = +alpha
        slope = float(np.polyfit(ks, lgs, deg=1)[0])
        decay_exp = slope
        exp_lifted = NeuroLifted.of(decay_exp)
        # Projective-limit Cauchy gluing requires summable dyadic differences (decay_exp > 0)
        gluing_ok = decay_exp > 0.0
    else:
        exp_lifted = NeuroLifted.of(1.0)
        gluing_ok = True

    # Core regulator-independent residue: coarsest plateau mean magnitude
    core_res = float(np.mean(scales[-1]))

    return NeuroResult(
        value=DyadicSmoothingResidueReport(
            algorithm_id="EN-ALG-16",
            n_dyadic_scales=max_dyadic_levels,
            dyadic_l2_differences=tuple(diffs),
            scaling_decay_exponent=exp_lifted,
            core_topological_residue=NeuroLifted.of(core_res),
            projective_limit_gluing_valid=gluing_ok,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Dyadic smoothing residue audit."),),
        provenance=prov,
    )
