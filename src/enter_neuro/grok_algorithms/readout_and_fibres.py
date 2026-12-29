"""EN-ALG-01..04: Destructive Readout, Observation Fibres, Ancillary Marginals, and Orbit Closure.

Documentary inspiration: EntPhil-v2, Math00-A/B, Big-Obs-Fibre-A, Fibre-Res-A,
Em07-A/B, X-Enter (transfer_status = ANALOGY_DECLARED, is_premise = False, BAR_INCREMENT = 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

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
class DestructiveReadoutReport:
    algorithm_id: str
    complement_leakage_fraction: NeuroLifted[float]
    retained_record_r2_on_target: NeuroLifted[float]
    discarded_complement_r2_on_target: NeuroLifted[float]
    interface_status: str
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "complement_leakage_fraction": self.complement_leakage_fraction.to_serializable(),
            "retained_record_r2_on_target": self.retained_record_r2_on_target.to_serializable(),
            "discarded_complement_r2_on_target": self.discarded_complement_r2_on_target.to_serializable(),
            "interface_status": self.interface_status,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class ObservationFibreReport:
    algorithm_id: str
    max_within_fibre_diameter: NeuroLifted[float]
    centered_modulus_omega: NeuroLifted[float]
    nonlinear_reconstruction_radius: NeuroLifted[float]
    hierarchy_tier: str
    n_collision_pairs: int
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "max_within_fibre_diameter": self.max_within_fibre_diameter.to_serializable(),
            "centered_modulus_omega": self.centered_modulus_omega.to_serializable(),
            "nonlinear_reconstruction_radius": self.nonlinear_reconstruction_radius.to_serializable(),
            "hierarchy_tier": self.hierarchy_tier,
            "n_collision_pairs": self.n_collision_pairs,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class AncillaryMarginalFibreReport:
    algorithm_id: str
    frechet_min_covariance: NeuroLifted[float]
    frechet_max_covariance: NeuroLifted[float]
    joint_fibre_ambiguity_width: NeuroLifted[float]
    sign_identifiable_from_marginals_alone: bool
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "frechet_min_covariance": self.frechet_min_covariance.to_serializable(),
            "frechet_max_covariance": self.frechet_max_covariance.to_serializable(),
            "joint_fibre_ambiguity_width": self.joint_fibre_ambiguity_width.to_serializable(),
            "sign_identifiable_from_marginals_alone": self.sign_identifiable_from_marginals_alone,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class OrbitReadoutClosureReport:
    algorithm_id: str
    max_gauge_orbit_spread: NeuroLifted[float]
    between_contrast_spread: NeuroLifted[float]
    closure_verdict: str
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "max_gauge_orbit_spread": self.max_gauge_orbit_spread.to_serializable(),
            "between_contrast_spread": self.between_contrast_spread.to_serializable(),
            "closure_verdict": self.closure_verdict,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


def _ols_r2(X: np.ndarray, y: np.ndarray) -> float:
    yc = y - float(np.mean(y))
    ss_tot = float(np.sum(yc * yc))
    if ss_tot <= 1e-20:
        return 0.0
    design = np.column_stack([np.ones(X.shape[0], dtype=np.float64), X])
    beta, _, _, _ = np.linalg.lstsq(design, yc, rcond=None)
    resid = yc - design @ beta
    return max(0.0, 1.0 - float(np.sum(resid * resid)) / ss_tot)


def destructive_readout_vs_decoder_audit(
    prequant_latents: np.ndarray,
    quantized_latents: np.ndarray,
    target_observable: np.ndarray,
    *,
    leakage_tolerance: float = 0.15,
    claim_id: str = "EN-ALG-01",
) -> NeuroResult[DestructiveReadoutReport]:
    """EN-ALG-01 (EntPhil-v2 / Math00-A/B): Separate discrete record from discarded quantization complement."""
    pq = np.asarray(prequant_latents, dtype=np.float64)
    ql = np.asarray(quantized_latents, dtype=np.float64)
    tgt = np.asarray(target_observable, dtype=np.float64).reshape(-1)
    if pq.ndim != 2 or pq.shape != ql.shape or pq.shape[0] != tgt.size:
        raise ValueError("prequant_latents, quantized_latents, and target_observable shapes must align.")

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.destructive_readout_vs_decoder_audit",
        claim_id=claim_id,
        params={"leakage_tolerance": leakage_tolerance, "n": tgt.size},
        input_digests={"pq": sha256_array(pq), "ql": sha256_array(ql), "tgt": sha256_array(tgt)},
        backend_mode="ENTPHIL_READOUT_AUDIT",
    )

    if tgt.size < 8 or not (np.all(np.isfinite(pq)) and np.all(np.isfinite(ql)) and np.all(np.isfinite(tgt))):
        miss = NeuroLifted.missing(
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES if tgt.size < 8 else NeuroMissingReason.NON_FINITE
        )
        return NeuroResult(
            value=DestructiveReadoutReport("EN-ALG-01", miss, miss, miss, "QUARANTINED_BOT_MISS"),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Insufficient readout samples."),),
            provenance=prov,
        )

    tot_energy = float(np.sum(pq * pq))
    if tot_energy <= 1e-20 or float(np.std(tgt)) <= 1e-15:
        miss = NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)
        return NeuroResult(
            value=DestructiveReadoutReport("EN-ALG-01", miss, miss, miss, "QUARANTINED_BOT_MISS"),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Zero-variance input."),),
            provenance=prov,
        )

    complement = pq - ql
    leak_frac = float(np.sum(complement * complement) / tot_energy)
    # Project onto top principal modes so OLS R^2 does not overfit when D=64 > N
    max_modes = max(1, min(6, tgt.size // 4))
    u_q, s_q, _ = np.linalg.svd(ql - np.mean(ql, axis=0, keepdims=True), full_matrices=False)
    u_c, s_c, _ = np.linalg.svd(complement - np.mean(complement, axis=0, keepdims=True), full_matrices=False)
    xq = u_q[:, :max_modes] * s_q[:max_modes]
    xc = u_c[:, :max_modes] * s_c[:max_modes]
    r2_rec = _ols_r2(xq, tgt)
    # Incremental target variance fraction residing strictly in discarded complement after record readout
    design_q = np.column_stack([np.ones(tgt.size, dtype=np.float64), xq])
    beta_q, _, _, _ = np.linalg.lstsq(design_q, tgt, rcond=None)
    unexplained = tgt - (design_q @ beta_q)
    raw_comp_on_unexp = _ols_r2(xc, unexplained)
    df_adj = max(0.0, 1.0 - (1.0 - raw_comp_on_unexp) * float(tgt.size - 1) / float(max(tgt.size - max_modes - 1, 1)))
    r2_comp = (1.0 - r2_rec) * df_adj

    if r2_comp <= leakage_tolerance and r2_rec > r2_comp:
        status = "DESTRUCTIVE_RECORD_SUFFICIENT"
    else:
        status = "COMPLEMENT_LEAKAGE_OBSTRUCTED"

    return NeuroResult(
        value=DestructiveReadoutReport(
            algorithm_id="EN-ALG-01",
            complement_leakage_fraction=NeuroLifted.of(leak_frac),
            retained_record_r2_on_target=NeuroLifted.of(r2_rec),
            discarded_complement_r2_on_target=NeuroLifted.of(r2_comp),
            interface_status=status,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "EntPhil destructive-readout audit."),),
        provenance=prov,
    )


def observational_fibre_ambiguity_audit(
    token_observations: np.ndarray,
    target_property: np.ndarray,
    *,
    fibre_epsilon: float = 0.25,
    claim_id: str = "EN-ALG-02",
) -> NeuroResult[ObservationFibreReport]:
    """EN-ALG-02 (Big-Obs-Fibre-A / Em07-A/B / EM-C01): Fibre diameter, centered modulus, and R0..R4 tier."""
    obs = np.asarray(token_observations, dtype=np.float64)
    tgt = np.asarray(target_property, dtype=np.float64).reshape(-1)
    if obs.ndim == 1:
        obs = obs.reshape(-1, 1)
    if obs.shape[0] != tgt.size or fibre_epsilon < 0.0:
        raise ValueError("token_observations and target_property must align with fibre_epsilon >= 0.")

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.observational_fibre_ambiguity_audit",
        claim_id=claim_id,
        params={"fibre_epsilon": fibre_epsilon, "n": tgt.size},
        input_digests={"obs": sha256_array(obs), "tgt": sha256_array(tgt)},
        backend_mode="OBSERVATION_FIBRE_MODULUS",
    )

    if tgt.size < 4 or not (np.all(np.isfinite(obs)) and np.all(np.isfinite(tgt))):
        miss = NeuroLifted.missing(
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES if tgt.size < 4 else NeuroMissingReason.NON_FINITE
        )
        return NeuroResult(
            value=ObservationFibreReport("EN-ALG-02", miss, miss, miss, "R0_UNIDENTIFIED", 0),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Quarantined fibre inputs."),),
            provenance=prov,
        )

    d_obs = np.linalg.norm(obs[:, None, :] - obs[None, :, :], axis=-1)
    d_tgt = np.abs(tgt[:, None] - tgt[None, :])
    tri = np.triu_indices(tgt.size, k=1)
    pair_obs = d_obs[tri]
    pair_tgt = d_tgt[tri]

    in_fibre = pair_obs <= fibre_epsilon
    n_col = int(np.count_nonzero(in_fibre))
    omega = float(np.max(pair_tgt[in_fibre])) if n_col > 0 else 0.0
    global_span = float(np.max(tgt) - np.min(tgt))
    rel_ambig = (omega / global_span) if global_span > 1e-15 else 0.0

    # Em07-A operational reconstruction hierarchy R0..R4
    if n_col == 0 or rel_ambig <= 0.02:
        tier = "R4_EXACT_FIBRE_FACTORIZATION"
    elif rel_ambig <= 0.15:
        tier = "R3_MODULUS_STABLE_RECONSTRUCTION"
    elif rel_ambig <= 0.40:
        tier = "R2_INTERVAL_PARTIAL_IDENTIFICATION"
    elif rel_ambig < 0.85:
        tier = "R1_WEAK_SUPPLEMENTARY_PROBE_NEEDED"
    else:
        tier = "R0_FIBRE_BLIND_AMBIGUITY"

    return NeuroResult(
        value=ObservationFibreReport(
            algorithm_id="EN-ALG-02",
            max_within_fibre_diameter=NeuroLifted.of(omega),
            centered_modulus_omega=NeuroLifted.of(omega),
            nonlinear_reconstruction_radius=NeuroLifted.of(0.5 * omega),
            hierarchy_tier=tier,
            n_collision_pairs=n_col,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Em07-A/B observation fibre audit."),),
        provenance=prov,
    )


def ancillary_marginal_joint_fibre_defect(
    marginal_modality_a: np.ndarray,
    marginal_modality_b: np.ndarray,
    *,
    claim_id: str = "EN-ALG-03",
) -> NeuroResult[AncillaryMarginalFibreReport]:
    """EN-ALG-03 (Big-Obs-Fibre-A thm:OF-ancillary / Fibre-Res-A): Uncoupled marginal covariance envelope.

    Given two unpaired/separate-cohort modality marginals (e.g. separate EEG cohort and fMRI cohort),
    computes exact Fréchet-Hoeffding comonotonic/countermonotonic covariance bounds showing that
    marginal token shifts alone cannot determine joint cross-modal coupling sign.
    """
    a = np.asarray(marginal_modality_a, dtype=np.float64).reshape(-1)
    b = np.asarray(marginal_modality_b, dtype=np.float64).reshape(-1)

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.ancillary_marginal_joint_fibre_defect",
        claim_id=claim_id,
        params={"n_a": a.size, "n_b": b.size},
        input_digests={"a": sha256_array(a), "b": sha256_array(b)},
        backend_mode="FRECHET_HOEFFDING_JOINT_FIBRE",
    )

    if min(a.size, b.size) < 4 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        miss = NeuroLifted.missing(
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES
            if min(a.size, b.size) < 4
            else NeuroMissingReason.NON_FINITE
        )
        return NeuroResult(
            value=AncillaryMarginalFibreReport("EN-ALG-03", miss, miss, miss, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Quarantined marginal inputs."),),
            provenance=prov,
        )

    # Evaluate empirical quantile functions on common grid of M = max(n_a, n_b) quantiles
    m_grid = max(a.size, b.size)
    q_grid = (np.arange(m_grid, dtype=np.float64) + 0.5) / float(m_grid)
    qa = np.quantile(a, q_grid)
    qb = np.quantile(b, q_grid)

    qa_c = qa - float(np.mean(qa))
    qb_c = qb - float(np.mean(qb))
    cov_max = float(np.mean(qa_c * qb_c))
    cov_min = float(np.mean(qa_c * qb_c[::-1]))
    width = cov_max - cov_min
    sign_ident = (cov_min > 0.0) or (cov_max < 0.0)

    return NeuroResult(
        value=AncillaryMarginalFibreReport(
            algorithm_id="EN-ALG-03",
            frechet_min_covariance=NeuroLifted.of(cov_min),
            frechet_max_covariance=NeuroLifted.of(cov_max),
            joint_fibre_ambiguity_width=NeuroLifted.of(width),
            sign_identifiable_from_marginals_alone=sign_ident,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Big-Obs-Fibre-A uncoupled joint fibre."),),
        provenance=prov,
    )


def positive_orbit_readout_closure_test(
    orbit_readout_matrix: np.ndarray,
    *,
    gauge_tolerance: float = 1e-3,
    min_contrast_separation: float = 1e-2,
    claim_id: str = "EN-ALG-04",
) -> NeuroResult[OrbitReadoutClosureReport]:
    """EN-ALG-04 (X-Enter / X-Enter-ST): Constancy on nuisance gauge orbits vs contrast separation.

    `orbit_readout_matrix` has shape `[n_contrasts, n_gauge_transforms]`: rows are distinct
    biological states; columns are nuisance gauge transformations (e.g. electrode re-referencing,
    channel permutation, global amplitude unit scaling).
    """
    M = np.asarray(orbit_readout_matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] < 2 or M.shape[1] < 2:
        raise ValueError("orbit_readout_matrix must be 2D with >=2 contrasts and >=2 gauge transforms.")

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.positive_orbit_readout_closure_test",
        claim_id=claim_id,
        params={"gauge_tolerance": gauge_tolerance, "min_contrast_separation": min_contrast_separation},
        input_digests={"M": sha256_array(M)},
        backend_mode="X_ENTER_ORBIT_CLOSURE",
    )

    if not np.all(np.isfinite(M)):
        miss = NeuroLifted.missing(NeuroMissingReason.NON_FINITE)
        return NeuroResult(
            value=OrbitReadoutClosureReport("EN-ALG-04", miss, miss, "QUARANTINED_BOT_MISS"),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Non-finite orbit matrix."),),
            provenance=prov,
        )

    gauge_spreads = np.ptp(M, axis=1)
    max_gauge = float(np.max(gauge_spreads))
    row_means = np.mean(M, axis=1)
    contrast_spread = float(np.ptp(row_means))

    if max_gauge > gauge_tolerance:
        verdict = "NUISANCE_GAUGE_SENSITIVE"
    elif contrast_spread < min_contrast_separation:
        verdict = "TRIVIALLY_CONSTANT_ON_WHOLE_DOMAIN"
    else:
        verdict = "SEPARATES_CONTRAST_MODULO_GAUGE"

    return NeuroResult(
        value=OrbitReadoutClosureReport(
            algorithm_id="EN-ALG-04",
            max_gauge_orbit_spread=NeuroLifted.of(max_gauge),
            between_contrast_spread=NeuroLifted.of(contrast_spread),
            closure_verdict=verdict,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "X-Enter orbit readout closure."),),
        provenance=prov,
    )
