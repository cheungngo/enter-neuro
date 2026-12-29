"""EN-ALG-22..24: Math08-A 3-Axis DAG Tiers, Series-VII Logarithmic Drift, Em07-Em13 4-Diagnostic Synthesis.

Documentary inspiration: Math08-A-v3, Series-VII-Enter-A, Em07-Em13-Unified-Synthesis (v2),
Three-Ledger ENT-L01 (ANALOGY_DECLARED, is_premise = False, BAR_INCREMENT = 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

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
from enter_neuro.grok_algorithms._catalog import STANDING_LEDGER_LOCKS


@dataclass(frozen=True)
class ThreeAxisDAGTierReport:
    algorithm_id: str
    effective_tiers: dict[str, tuple[int, int, int]]
    pareto_frontier_nodes: tuple[str, ...]
    incomparable_pair_count: int
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "effective_tiers": {k: list(v) for k, v in self.effective_tiers.items()},
            "pareto_frontier_nodes": list(self.pareto_frontier_nodes),
            "incomparable_pair_count": self.incomparable_pair_count,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class LogarithmicDriftRegimeReport:
    algorithm_id: str
    fitted_exponent_beta: NeuroLifted[float]
    terminal_scaled_rate_h_tstar: NeuroLifted[float]
    terminal_deceleration_q: NeuroLifted[float]
    horizon_integral_converges_if_extrapolated: bool
    regime_label: str
    infinite_time_extrapolation_claimed: bool = False
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "fitted_exponent_beta": self.fitted_exponent_beta.to_serializable(),
            "terminal_scaled_rate_h_tstar": self.terminal_scaled_rate_h_tstar.to_serializable(),
            "terminal_deceleration_q": self.terminal_deceleration_q.to_serializable(),
            "horizon_integral_converges_if_extrapolated": self.horizon_integral_converges_if_extrapolated,
            "regime_label": self.regime_label,
            "infinite_time_extrapolation_claimed": self.infinite_time_extrapolation_claimed,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class FourDiagnosticSynthesisReport:
    algorithm_id: str
    d1_fibre_identifiable: bool
    d2_modulus_radius: float
    d3_resource_budget_feasible: bool
    d4_composed_error_bound: float
    compositional_root_degradation_triggered: bool
    three_ledger_status: str
    standing_locks_intact: bool
    overall_synthesis_verdict: str
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "d1_fibre_identifiable": self.d1_fibre_identifiable,
            "d2_modulus_radius": self.d2_modulus_radius,
            "d3_resource_budget_feasible": self.d3_resource_budget_feasible,
            "d4_composed_error_bound": self.d4_composed_error_bound,
            "compositional_root_degradation_triggered": self.compositional_root_degradation_triggered,
            "three_ledger_status": self.three_ledger_status,
            "standing_locks_intact": self.standing_locks_intact,
            "overall_synthesis_verdict": self.overall_synthesis_verdict,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


def three_axis_pareto_dag_tier_propagation(
    local_node_tiers: Mapping[str, tuple[int, int, int]],
    parent_edges: Mapping[str, Sequence[str]],
    *,
    claim_id: str = "EN-ALG-22",
) -> NeuroResult[ThreeAxisDAGTierReport]:
    """EN-ALG-22 (Math08-A-v3): Three axes replace one total order; componentwise ancestor minimum."""
    if not local_node_tiers:
        raise ValueError("local_node_tiers must be non-empty.")

    for nid, vec in local_node_tiers.items():
        if len(vec) != 3:
            raise ValueError(f"Node {nid!r} must supply a 3-axis integer tuple (rigor, calibration, replication).")

    memo: dict[str, tuple[int, int, int]] = {}
    visiting: set[str] = set()

    def _resolve(node: str) -> tuple[int, int, int]:
        if node in memo:
            return memo[node]
        if node in visiting:
            raise ValueError(f"Cycle detected in claim DAG at {node!r}.")
        if node not in local_node_tiers:
            raise KeyError(f"Parent node {node!r} missing from local_node_tiers.")
        visiting.add(node)
        cur = tuple(int(v) for v in local_node_tiers[node])
        parents = parent_edges[node] if node in parent_edges else ()
        for par in parents:
            p_vec = _resolve(par)
            cur = (min(cur[0], p_vec[0]), min(cur[1], p_vec[1]), min(cur[2], p_vec[2]))
        visiting.remove(node)
        memo[node] = cur
        return cur

    for nid in sorted(local_node_tiers):
        _resolve(nid)

    nodes = sorted(memo)
    frontier: list[str] = []
    incomp = 0
    for i, u in enumerate(nodes):
        tu = memo[u]
        dominated = False
        for v in nodes:
            if u == v:
                continue
            tv = memo[v]
            if all(tv[a] >= tu[a] for a in range(3)) and any(tv[a] > tu[a] for a in range(3)):
                dominated = True
                break
        if not dominated:
            frontier.append(u)
        for v in nodes[i + 1 :]:
            tv = memo[v]
            u_ge_v = all(tu[a] >= tv[a] for a in range(3))
            v_ge_u = all(tv[a] >= tu[a] for a in range(3))
            if not u_ge_v and not v_ge_u:
                incomp += 1

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.three_axis_pareto_dag_tier_propagation",
        claim_id=claim_id,
        params={"n_nodes": len(nodes)},
        input_digests={},
        backend_mode="MATH08A_THREE_AXIS_LATTICE",
    )

    return NeuroResult(
        value=ThreeAxisDAGTierReport(
            algorithm_id="EN-ALG-22",
            effective_tiers=memo,
            pareto_frontier_nodes=tuple(frontier),
            incomparable_pair_count=incomp,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Math08-A-v3 3-axis tier propagation."),),
        provenance=prov,
    )


def logarithmic_aging_drift_regime_classifier(
    ages_or_times: np.ndarray,
    trajectory_scale_a: np.ndarray,
    *,
    anchor_t_star: float = 10.0,
    claim_id: str = "EN-ALG-23",
) -> NeuroResult[LogarithmicDriftRegimeReport]:
    """EN-ALG-23 (Series-VII Conjecture Workbench): Fit a(t) = c * (t/t*) * (log(t/t*))^beta.

    Computes exact kinematic quantities `H(t) t* = (1 + beta / log(t/t*)) / (t/t*)` and
    `q(t) = -1 - H_dot / H^2` at the right edge of the observed age/time range, refusing
    extrapolation to infinite time (`infinite_time_extrapolation_claimed = False`).
    """
    t_arr = np.asarray(ages_or_times, dtype=np.float64).reshape(-1)
    a_arr = np.asarray(trajectory_scale_a, dtype=np.float64).reshape(-1)
    if t_arr.size != a_arr.size or anchor_t_star <= 0.0:
        raise ValueError("ages_or_times and trajectory_scale_a must align with anchor_t_star > 0.")

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.logarithmic_aging_drift_regime_classifier",
        claim_id=claim_id,
        params={"n": t_arr.size, "anchor_t_star": anchor_t_star},
        input_digests={"t": sha256_array(t_arr), "a": sha256_array(a_arr)},
        backend_mode="SERIES_VII_LOGARITHMIC_FAMILY",
    )

    # Require t / t* > e^{0.25} so log(t / t*) > 0.25 is strictly positive and well-conditioned
    valid_domain = (
        t_arr.size >= 5
        and np.all(np.isfinite(t_arr))
        and np.all(np.isfinite(a_arr))
        and np.all(t_arr > anchor_t_star * math.exp(0.25))
        and np.all(a_arr > 0.0)
    )
    if not valid_domain:
        miss = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
        return NeuroResult(
            value=LogarithmicDriftRegimeReport("EN-ALG-23", miss, miss, miss, False, "QUARANTINED_DOMAIN"),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Invalid logarithmic domain."),),
            provenance=prov,
        )

    tau = t_arr / anchor_t_star
    log_tau = np.log(tau)
    log_log_tau = np.log(log_tau)
    if float(np.std(log_log_tau)) <= 1e-12:
        miss = NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)
        return NeuroResult(
            value=LogarithmicDriftRegimeReport("EN-ALG-23", miss, miss, miss, False, "DEGENERATE_AGES"),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Zero variance in log(log(t/t*))."),),
            provenance=prov,
        )

    # log(a / tau) = log(c) + beta * log(log(tau))
    y_reg = np.log(a_arr / tau)
    beta = float(np.polyfit(log_log_tau, y_reg, deg=1)[0])

    tau_end = float(np.max(tau))
    L_end = math.log(tau_end)
    # Exact Series-VII formulas:
    # H(t) t* = (1 + beta / L) / tau
    # d(H t*)/d(tau) = -( (1 + beta / L) + beta / L^2 ) / tau^2
    # q = -1 - H_dot / H^2
    u_fac = 1.0 + (beta / L_end)
    h_tstar = u_fac / tau_end
    if abs(u_fac) <= 1e-12:
        q_lifted: NeuroLifted[float] = NeuroLifted.missing(NeuroMissingReason.ZERO_STANDARD_ERROR)
    else:
        h_prime = -(u_fac + (beta / (L_end * L_end))) / (tau_end * tau_end)
        q_val = -1.0 - (h_prime / (h_tstar * h_tstar))
        q_lifted = NeuroLifted.of(q_val)

    converges = beta > 1.0
    if beta > 1.0:
        regime = "CONVERGENT_INTEGRAL_ISOLATION_CANDIDATE"
    elif beta > 0.0:
        regime = "MARGINAL_LOGARITHMIC_DRIFT_DIVERGENT_INTEGRAL"
    else:
        regime = "SUB_LINEAR_DECELERATING_DRIFT"

    return NeuroResult(
        value=LogarithmicDriftRegimeReport(
            algorithm_id="EN-ALG-23",
            fitted_exponent_beta=NeuroLifted.of(beta),
            terminal_scaled_rate_h_tstar=NeuroLifted.of(h_tstar),
            terminal_deceleration_q=q_lifted,
            horizon_integral_converges_if_extrapolated=converges,
            regime_label=regime,
            infinite_time_extrapolation_claimed=False,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Series-VII logarithmic drift audit."),),
        provenance=prov,
    )


def four_diagnostic_operational_synthesis(
    *,
    within_fibre_diameter: float,
    stage1_error_eps: float,
    stage2_holder_exponent: float,
    stage2_lipschitz_const: float,
    accessible_memory_m: int,
    required_labels_n: int,
    n_samples_input: int,
    n_samples_consumed: int,
    complement_leakage_fraction: float,
    max_allowed_leakage: float = 0.20,
    claim_id: str = "EN-ALG-24",
) -> NeuroResult[FourDiagnosticSynthesisReport]:
    """EN-ALG-24 (Em07-Em13-Unified-Synthesis v2 & Three-Ledger ENT-L01): 4-diagnostic synthesis.

    Checks (D1) Fibre identifiability, (D2) Centered modulus radius `omega/2`,
    (D3) Resource/memory feasibility `m >= N`, (D4) Compositional Holder degradation
    (`L2 * eps^alpha` turning linear `eps` into `sqrt(eps)` or `eps^{1/3}` when `alpha < 1`),
    Three-Ledger destructive-readout accounting, and all `STANDING_LEDGER_LOCKS`.
    """
    if stage1_error_eps < 0.0 or not (0.0 < stage2_holder_exponent <= 1.0) or stage2_lipschitz_const < 0.0:
        raise ValueError("Require eps >= 0, holder_exponent in (0, 1], lipschitz_const >= 0.")

    d1_ok = within_fibre_diameter <= 0.15
    d2_rad = 0.5 * max(0.0, within_fibre_diameter)
    d3_ok = accessible_memory_m >= required_labels_n
    composed_err = float(stage2_lipschitz_const * (stage1_error_eps ** stage2_holder_exponent))
    root_deg = stage2_holder_exponent < 0.999

    ledger_ok = (
        0 < n_samples_consumed <= n_samples_input
        and 0.0 <= complement_leakage_fraction <= max_allowed_leakage
    )
    ledger_status = "THREE_LEDGER_PASSED" if ledger_ok else "THREE_LEDGER_STOP_TRIGGERED"

    locks_ok = (
        STANDING_LEDGER_LOCKS["bar_increment"] == 0
        and STANDING_LEDGER_LOCKS["is_premise"] is False
        and STANDING_LEDGER_LOCKS["host_c_created"] is False
        and STANDING_LEDGER_LOCKS["cortical_register_bar"] == "0/3"
        and STANDING_LEDGER_LOCKS["time_machine_bar"] == "0/3"
        and STANDING_LEDGER_LOCKS["transfer_status"] == "ANALOGY_DECLARED"
    )

    if d1_ok and d3_ok and ledger_ok and locks_ok and composed_err <= 0.25:
        verdict = "OPERATIONAL_RECONSTRUCTION_ADMISSIBLE_ADR005"
    else:
        verdict = "OBSTRUCTED_OR_RESOURCE_LIMITED"

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.four_diagnostic_operational_synthesis",
        claim_id=claim_id,
        params={
            "stage1_error_eps": stage1_error_eps,
            "stage2_holder_exponent": stage2_holder_exponent,
            "m": accessible_memory_m,
            "N": required_labels_n,
        },
        input_digests={},
        backend_mode="EM07_EM13_UNIFIED_SYNTHESIS_V2",
    )

    return NeuroResult(
        value=FourDiagnosticSynthesisReport(
            algorithm_id="EN-ALG-24",
            d1_fibre_identifiable=d1_ok,
            d2_modulus_radius=d2_rad,
            d3_resource_budget_feasible=d3_ok,
            d4_composed_error_bound=composed_err,
            compositional_root_degradation_triggered=root_deg,
            three_ledger_status=ledger_status,
            standing_locks_intact=locks_ok,
            overall_synthesis_verdict=verdict,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Em07-Em13 Unified Synthesis v2."),),
        provenance=prov,
    )
