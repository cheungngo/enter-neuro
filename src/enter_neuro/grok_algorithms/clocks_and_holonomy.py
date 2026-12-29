"""EN-ALG-05..08: Cyclic Clock (D-1)/D Ceilings, Two-Rate De-Aliasing, Winding, and Holonomy.

Documentary inspiration: Clock-Bandwidth-A/B, Chrono-NoClock-A, Em10-A/B, P1-TwoClock-A,
P2-Holonomy-ST-v2, Math05-B (transfer_status = ANALOGY_DECLARED, is_premise = False, BAR_INCREMENT = 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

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
class CyclicClockCeilingReport:
    algorithm_id: str
    orbit_dimension_d: int
    theoretical_orbit_fraction: float
    missing_piece_inv_d: float
    empirical_phase_concentration: NeuroLifted[float]
    noise_attenuated_effective_fraction: NeuroLifted[float]
    exceeds_noiseless_ceiling: bool
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "orbit_dimension_d": self.orbit_dimension_d,
            "theoretical_orbit_fraction": self.theoretical_orbit_fraction,
            "missing_piece_inv_d": self.missing_piece_inv_d,
            "empirical_phase_concentration": self.empirical_phase_concentration.to_serializable(),
            "noise_attenuated_effective_fraction": self.noise_attenuated_effective_fraction.to_serializable(),
            "exceeds_noiseless_ceiling": self.exceeds_noiseless_ceiling,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class TwoRateDealiasingReport:
    algorithm_id: str
    rate_a_hz: float
    rate_b_hz: float
    smallest_singular_value: NeuroLifted[float]
    frame_coercivity_inv_smin: NeuroLifted[float]
    worst_input_sine_tick_floor_a: float
    worst_input_sine_tick_floor_b: float
    dealiased_identifiable: bool
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "rate_a_hz": self.rate_a_hz,
            "rate_b_hz": self.rate_b_hz,
            "smallest_singular_value": self.smallest_singular_value.to_serializable(),
            "frame_coercivity_inv_smin": self.frame_coercivity_inv_smin.to_serializable(),
            "worst_input_sine_tick_floor_a": self.worst_input_sine_tick_floor_a,
            "worst_input_sine_tick_floor_b": self.worst_input_sine_tick_floor_b,
            "dealiased_identifiable": self.dealiased_identifiable,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class PeriodicWindingReport:
    algorithm_id: str
    net_winding_number: NeuroLifted[float]
    max_step_angle_rad: NeuroLifted[float]
    nyquist_branch_slip_count: int
    winding_uniquely_resolved: bool
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "net_winding_number": self.net_winding_number.to_serializable(),
            "max_step_angle_rad": self.max_step_angle_rad.to_serializable(),
            "nyquist_branch_slip_count": self.nyquist_branch_slip_count,
            "winding_uniquely_resolved": self.winding_uniquely_resolved,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class CollarHolonomyReport:
    algorithm_id: str
    n_loop_nodes: int
    holonomy_frobenius_defect: NeuroLifted[float]
    max_eigenangle_rad: NeuroLifted[float]
    boxcar_3jet_residual: NeuroLifted[float]
    flat_connection_compatible: bool
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "n_loop_nodes": self.n_loop_nodes,
            "holonomy_frobenius_defect": self.holonomy_frobenius_defect.to_serializable(),
            "max_eigenangle_rad": self.max_eigenangle_rad.to_serializable(),
            "boxcar_3jet_residual": self.boxcar_3jet_residual.to_serializable(),
            "flat_connection_compatible": self.flat_connection_compatible,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


def cyclic_clock_orbit_ceiling_audit(
    observed_phases_rad: np.ndarray,
    *,
    orbit_dimension_d: int,
    claim_id: str = "EN-ALG-05",
) -> NeuroResult[CyclicClockCeilingReport]:
    """EN-ALG-05 (Clock-Bandwidth-A/B / Series-I-IB): Orthogonal-orbit fraction (D-1)/D & noisy readout."""
    if orbit_dimension_d < 2:
        raise ValueError("orbit_dimension_d must be >= 2.")
    ph = np.asarray(observed_phases_rad, dtype=np.float64).reshape(-1)
    theo_frac = float((orbit_dimension_d - 1) / orbit_dimension_d)
    inv_d = float(1.0 / orbit_dimension_d)

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.cyclic_clock_orbit_ceiling_audit",
        claim_id=claim_id,
        params={"orbit_dimension_d": orbit_dimension_d, "n": ph.size},
        input_digests={"phases": sha256_array(ph)},
        backend_mode="CLOCK_BANDWIDTH_ORBIT",
    )

    if ph.size < 4 or not np.all(np.isfinite(ph)):
        miss = NeuroLifted.missing(
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES if ph.size < 4 else NeuroMissingReason.NON_FINITE
        )
        return NeuroResult(
            value=CyclicClockCeilingReport(
                "EN-ALG-05", orbit_dimension_d, theo_frac, inv_d, miss, miss, False
            ),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Quarantined clock phases."),),
            provenance=prov,
        )

    # Mean resultant length R in [0, 1] measures phase preparation/readout coherence
    r_conc = float(np.abs(np.mean(np.exp(1j * ph))))
    eff_frac = theo_frac * r_conc
    exceeds = eff_frac > (theo_frac + 1e-12)

    return NeuroResult(
        value=CyclicClockCeilingReport(
            algorithm_id="EN-ALG-05",
            orbit_dimension_d=orbit_dimension_d,
            theoretical_orbit_fraction=theo_frac,
            missing_piece_inv_d=inv_d,
            empirical_phase_concentration=NeuroLifted.of(r_conc),
            noise_attenuated_effective_fraction=NeuroLifted.of(eff_frac),
            exceeds_noiseless_ceiling=exceeds,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Clock-Bandwidth-A/B orbit ceiling."),),
        provenance=prov,
    )


def two_rate_coprime_clock_dealiasing(
    candidate_freqs_hz: np.ndarray,
    *,
    rate_a_hz: float,
    rate_b_hz: float,
    n_ticks_a: int = 32,
    n_ticks_b: int = 32,
    offset_b_s: float = 0.0137,
    min_singular_value: float = 1e-2,
    claim_id: str = "EN-ALG-06",
) -> NeuroResult[TwoRateDealiasingReport]:
    """EN-ALG-06 (Em10-A / P1-TwoClock-A / Math05-B): Joint two-rate Fourier coercivity & sine tick floor."""
    if rate_a_hz <= 0.0 or rate_b_hz <= 0.0 or n_ticks_a < 2 or n_ticks_b < 2:
        raise ValueError("Sampling rates and tick counts must be positive.")
    freqs = np.asarray(candidate_freqs_hz, dtype=np.float64).reshape(-1)
    if freqs.size < 1:
        raise ValueError("Provide at least one candidate frequency.")

    f_max = float(np.max(np.abs(freqs)))
    # Em10-A: worst-input single-tick discretization error on bandlimited modes scales as sin(min(pi/2, pi * f * dt))
    sine_a = float(math.sin(min(0.5 * math.pi, math.pi * f_max / rate_a_hz)))
    sine_b = float(math.sin(min(0.5 * math.pi, math.pi * f_max / rate_b_hz)))

    t_a = np.arange(n_ticks_a, dtype=np.float64) / rate_a_hz
    t_b = offset_b_s + (np.arange(n_ticks_b, dtype=np.float64) / rate_b_hz)
    t_joint = np.concatenate([t_a, t_b])

    # Real cosine+sine Fourier dictionary at candidate frequencies
    cols = [np.ones(t_joint.size, dtype=np.float64)]
    for f in freqs:
        if abs(f) > 1e-12:
            cols.append(np.cos(2.0 * math.pi * f * t_joint))
            cols.append(np.sin(2.0 * math.pi * f * t_joint))
    design = np.column_stack(cols) / math.sqrt(float(t_joint.size))

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.two_rate_coprime_clock_dealiasing",
        claim_id=claim_id,
        params={"rate_a_hz": rate_a_hz, "rate_b_hz": rate_b_hz, "n_freqs": freqs.size},
        input_digests={"freqs": sha256_array(freqs)},
        backend_mode="EM10A_TWORATE_FOURIER",
    )

    svals = linalg.svdvals(design)
    s_min = float(np.min(svals))
    if not math.isfinite(s_min) or s_min <= 1e-14:
        return NeuroResult(
            value=TwoRateDealiasingReport(
                "EN-ALG-06",
                rate_a_hz,
                rate_b_hz,
                NeuroLifted.of(0.0),
                NeuroLifted.missing(NeuroMissingReason.RANK_DEFICIENT_DESIGN),
                sine_a,
                sine_b,
                False,
            ),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Aliased rank-deficient two-rate clock."),),
            provenance=prov,
        )

    identifiable = s_min >= min_singular_value
    return NeuroResult(
        value=TwoRateDealiasingReport(
            algorithm_id="EN-ALG-06",
            rate_a_hz=rate_a_hz,
            rate_b_hz=rate_b_hz,
            smallest_singular_value=NeuroLifted.of(s_min),
            frame_coercivity_inv_smin=NeuroLifted.of(1.0 / s_min),
            worst_input_sine_tick_floor_a=sine_a,
            worst_input_sine_tick_floor_b=sine_b,
            dealiased_identifiable=identifiable,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Em10-A two-rate dealiasing audit."),),
        provenance=prov,
    )


def periodic_winding_ambiguity_detector(
    planar_trajectory: np.ndarray,
    *,
    slip_angle_threshold_rad: float = 0.75 * math.pi,
    claim_id: str = "EN-ALG-07",
) -> NeuroResult[PeriodicWindingReport]:
    """EN-ALG-07 (Chrono-NoClock-A / Series-X-Enter-A): Periodic clock winding & Nyquist slip check."""
    traj = np.asarray(planar_trajectory, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[1] < 2:
        raise ValueError("planar_trajectory must have shape [T, >=2].")

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.periodic_winding_ambiguity_detector",
        claim_id=claim_id,
        params={"t_steps": traj.shape[0], "slip_angle_threshold_rad": slip_angle_threshold_rad},
        input_digests={"traj": sha256_array(traj[:, :2])},
        backend_mode="CHRONO_NOCLOCK_WINDING",
    )

    if traj.shape[0] < 4 or not np.all(np.isfinite(traj[:, :2])):
        miss = NeuroLifted.missing(
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES if traj.shape[0] < 4 else NeuroMissingReason.NON_FINITE
        )
        return NeuroResult(
            value=PeriodicWindingReport("EN-ALG-07", miss, miss, 0, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Quarantined planar trajectory."),),
            provenance=prov,
        )

    centered = traj[:, :2] - np.mean(traj[:, :2], axis=0, keepdims=True)
    radii = np.linalg.norm(centered, axis=1)
    if float(np.min(radii)) <= 1e-12:
        miss = NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)
        return NeuroResult(
            value=PeriodicWindingReport("EN-ALG-07", miss, miss, 0, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Origin-crossing singular winding."),),
            provenance=prov,
        )

    angles = np.arctan2(centered[:, 1], centered[:, 0])
    # Principal step differences in (-pi, pi]
    dtheta = (angles[1:] - angles[:-1] + math.pi) % (2.0 * math.pi) - math.pi
    slips = int(np.count_nonzero(np.abs(dtheta) >= slip_angle_threshold_rad))
    max_step = float(np.max(np.abs(dtheta)))
    winding = float(np.sum(dtheta) / (2.0 * math.pi))

    return NeuroResult(
        value=PeriodicWindingReport(
            algorithm_id="EN-ALG-07",
            net_winding_number=NeuroLifted.of(winding),
            max_step_angle_rad=NeuroLifted.of(max_step),
            nyquist_branch_slip_count=slips,
            winding_uniquely_resolved=(slips == 0),
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Chrono-NoClock-A winding certificate."),),
        provenance=prov,
    )


def conical_collar_holonomy_audit(
    loop_node_views: Sequence[np.ndarray],
    *,
    flat_tolerance: float = 0.10,
    claim_id: str = "EN-ALG-08",
) -> NeuroResult[CollarHolonomyReport]:
    """EN-ALG-08 (P2-Holonomy-ST-v2 / Em10-B): Closed-loop Procrustes holonomy & boxcar 3-jet residual.

    Given `M >= 3` ordered modal/regional views `[N_states, D]` forming a closed cycle
    `V_0 -> V_1 -> ... -> V_{M-1} -> V_0`, computes orthogonal parallel transport `Q_{i,i+1}`
    on each link, multiplies around the loop `Phi_hol = Q_{M-1,0} ... Q_{0,1}`, and extracts
    Frobenius curvature defect `||Phi_hol - I||_F` and discrete 3-jet stencil residual.
    """
    m_nodes = len(loop_node_views)
    if m_nodes < 3:
        raise ValueError("Holonomy loop requires >= 3 ordered node views.")

    mats = [np.asarray(v, dtype=np.float64) for v in loop_node_views]
    shape0 = mats[0].shape
    if len(shape0) != 2 or any(m.shape != shape0 for m in mats):
        raise ValueError("All loop_node_views must be 2D matrices of identical [N_states, D] shape.")

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.conical_collar_holonomy_audit",
        claim_id=claim_id,
        params={"n_loop_nodes": m_nodes, "shape": list(shape0), "flat_tolerance": flat_tolerance},
        input_digests={f"v{i}": sha256_array(mats[i]) for i in range(m_nodes)},
        backend_mode="P2_PROCRUSTES_HOLONOMY",
    )

    if shape0[0] < 3 or any(not np.all(np.isfinite(m)) for m in mats):
        miss = NeuroLifted.missing(
            NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES if shape0[0] < 3 else NeuroMissingReason.NON_FINITE
        )
        return NeuroResult(
            value=CollarHolonomyReport("EN-ALG-08", m_nodes, miss, miss, miss, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Quarantined loop views."),),
            provenance=prov,
        )

    dim = shape0[1]
    phi_hol = np.eye(dim, dtype=np.float64)
    centered_mats = [m - np.mean(m, axis=0, keepdims=True) for m in mats]

    for i in range(m_nodes):
        a = centered_mats[i]
        b = centered_mats[(i + 1) % m_nodes]
        # Orthogonal Procrustes link Q minimizing ||a Q - b||_F
        u, _, vt = linalg.svd(a.T @ b, full_matrices=False)
        q_link = u @ vt
        phi_hol = phi_hol @ q_link

    frob_defect = float(linalg.norm(phi_hol - np.eye(dim), ord="fro"))
    eigvals = linalg.eigvals(phi_hol)
    angles = np.abs(np.angle(eigvals))
    max_ang = float(np.max(angles))

    # Boxcar 3-jet discrete third-difference norm along cyclic node norms
    node_energies = np.asarray([float(linalg.norm(c, ord="fro")) for c in centered_mats])
    cyc = np.concatenate([node_energies, node_energies[:3]])
    d3 = cyc[3:] - 3.0 * cyc[2:-1] + 3.0 * cyc[1:-2] - cyc[:-3]
    jet3_res = float(np.sqrt(np.mean(d3 * d3)))

    return NeuroResult(
        value=CollarHolonomyReport(
            algorithm_id="EN-ALG-08",
            n_loop_nodes=m_nodes,
            holonomy_frobenius_defect=NeuroLifted.of(frob_defect),
            max_eigenangle_rad=NeuroLifted.of(max_ang),
            boxcar_3jet_residual=NeuroLifted.of(jet3_res),
            flat_connection_compatible=(frob_defect <= flat_tolerance),
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "P2-Holonomy-ST-v2 collar holonomy."),),
        provenance=prov,
    )
