"""EN-ALG-09..12: Codebook Saturation, Epoch Replacement Pilot, History Ceiling, Thermal Frontier.

Documentary inspiration: Math01-A/B/C, Red06-K/L/N, Series-I-IB-Enter-A, En02-B,
En-Thermal-A..E, Math03-A..D (transfer_status = ANALOGY_DECLARED, is_premise = False, BAR_INCREMENT = 0).
"""

from __future__ import annotations

import math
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
class CodebookSaturationReport:
    algorithm_id: str
    dimension_d: int
    rank_cap_k: int
    unrestricted_branch_min: int
    orthogonal_deficit: float
    rank_two_coordinate_min: int
    divisible_without_overflow_branch: bool
    empirical_active_codes_mean: NeuroLifted[float]
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "dimension_d": self.dimension_d,
            "rank_cap_k": self.rank_cap_k,
            "unrestricted_branch_min": self.unrestricted_branch_min,
            "orthogonal_deficit": self.orthogonal_deficit,
            "rank_two_coordinate_min": self.rank_two_coordinate_min,
            "divisible_without_overflow_branch": self.divisible_without_overflow_branch,
            "empirical_active_codes_mean": self.empirical_active_codes_mean.to_serializable(),
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class EpochLossPilotReport:
    algorithm_id: str
    code_dimension_d: int
    replacement_weight: float
    small_reach_loss_p: float
    large_reach_loss_p: float
    small_reach_optimal_error: float
    large_reach_optimal_error: float
    strict_epoch_gap: float
    empirical_error_respects_floor: NeuroLifted[bool]
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "code_dimension_d": self.code_dimension_d,
            "replacement_weight": self.replacement_weight,
            "small_reach_loss_p": self.small_reach_loss_p,
            "large_reach_loss_p": self.large_reach_loss_p,
            "small_reach_optimal_error": self.small_reach_optimal_error,
            "large_reach_optimal_error": self.large_reach_optimal_error,
            "strict_epoch_gap": self.strict_epoch_gap,
            "empirical_error_respects_floor": self.empirical_error_respects_floor.to_serializable(),
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class HistoryMemoryCeilingReport:
    algorithm_id: str
    n_history_labels: int
    accessible_classical_symbols_m: int
    exact_success_ceiling: float
    claimed_empirical_accuracy: NeuroLifted[float]
    side_channel_leakage_suspected: bool
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "n_history_labels": self.n_history_labels,
            "accessible_classical_symbols_m": self.accessible_classical_symbols_m,
            "exact_success_ceiling": self.exact_success_ceiling,
            "claimed_empirical_accuracy": self.claimed_empirical_accuracy.to_serializable(),
            "side_channel_leakage_suspected": self.side_channel_leakage_suspected,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class ThermalRecoveryFrontierReport:
    algorithm_id: str
    transmissivity_eta: float
    thermal_population_q: float
    fixed_energy_record_fidelity: float
    coherent_advantage_over_record: float
    beats_half_threshold_met: bool
    cutoff_tail_at_m: float
    reset_budget_feasible: bool
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "transmissivity_eta": self.transmissivity_eta,
            "thermal_population_q": self.thermal_population_q,
            "fixed_energy_record_fidelity": self.fixed_energy_record_fidelity,
            "coherent_advantage_over_record": self.coherent_advantage_over_record,
            "beats_half_threshold_met": self.beats_half_threshold_met,
            "cutoff_tail_at_m": self.cutoff_tail_at_m,
            "reset_budget_feasible": self.reset_budget_feasible,
            "transfer_status": self.transfer_status,
            "is_premise": self.is_premise,
            "bar_increment": self.bar_increment,
        }


def codebook_saturation_and_branch_floor(
    token_ids: np.ndarray,
    *,
    dimension_d: int = 64,
    rank_cap_k: int = 8,
    claim_id: str = "EN-ALG-09",
) -> NeuroResult[CodebookSaturationReport]:
    """EN-ALG-09 (Math01-A/B/C & Red06-K/L/N): Branch floors, orthogonal deficit, and rank-2 parity."""
    if dimension_d < 2 or rank_cap_k < 1 or rank_cap_k > dimension_d:
        raise ValueError("Require 1 <= rank_cap_k <= dimension_d and dimension_d >= 2.")
    ids_arr = np.asarray(token_ids, dtype=np.int64)
    if ids_arr.ndim != 2:
        raise ValueError("token_ids must be 2D [N_tokens, N_codebooks].")

    branch_min = int(math.ceil(dimension_d / float(rank_cap_k)))
    rem = dimension_d % rank_cap_k
    orth_deficit = float((rem * (rank_cap_k - rem)) / float(dimension_d * dimension_d))
    # Math01-C exact rank-two coordinate minimum: d/2 for even d, (d+3)/2 for odd d
    rank2_min = (dimension_d // 2) if (dimension_d % 2 == 0) else ((dimension_d + 3) // 2)
    divisible = rem == 0

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.codebook_saturation_and_branch_floor",
        claim_id=claim_id,
        params={"dimension_d": dimension_d, "rank_cap_k": rank_cap_k},
        input_digests={"ids": sha256_array(ids_arr)},
        backend_mode="RED06_MATH01_SATURATION",
    )

    if ids_arr.shape[0] == 0:
        active_mean: NeuroLifted[float] = NeuroLifted.missing(NeuroMissingReason.EMPTY_TOKEN_SEQUENCE)
    else:
        active_counts = [len(np.unique(ids_arr[:, c])) for c in range(ids_arr.shape[1])]
        active_mean = NeuroLifted.of(float(np.mean(active_counts)))

    return NeuroResult(
        value=CodebookSaturationReport(
            algorithm_id="EN-ALG-09",
            dimension_d=dimension_d,
            rank_cap_k=rank_cap_k,
            unrestricted_branch_min=branch_min,
            orthogonal_deficit=orth_deficit,
            rank_two_coordinate_min=rank2_min,
            divisible_without_overflow_branch=divisible,
            empirical_active_codes_mean=active_mean,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Math01/Red06 codebook saturation."),),
        provenance=prov,
    )


def epoch_loss_replacement_pilot(
    *,
    code_dimension_d: int,
    small_reach_loss_p: float,
    large_reach_loss_p: float,
    empirical_small_reach_error: float | None = None,
    claim_id: str = "EN-ALG-10",
) -> NeuroResult[EpochLossPilotReport]:
    """EN-ALG-10 (Series-I-IB Epoch Pilot / Em05-B): Exact flagged-erasure error p(1 - 1/d^2)."""
    if code_dimension_d < 2:
        raise ValueError("code_dimension_d must be >= 2.")
    if not (0.0 <= large_reach_loss_p <= 1.0 and 0.0 <= small_reach_loss_p <= 1.0):
        raise ValueError("Loss probabilities must lie in [0, 1].")

    repl = 1.0 - (1.0 / float(code_dimension_d * code_dimension_d))
    err_small = small_reach_loss_p * repl
    err_large = large_reach_loss_p * repl
    gap = err_small - err_large

    if empirical_small_reach_error is None:
        respects: NeuroLifted[bool] = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
    elif not math.isfinite(empirical_small_reach_error):
        respects = NeuroLifted.missing(NeuroMissingReason.NON_FINITE)
    else:
        respects = NeuroLifted.of_value(bool(empirical_small_reach_error >= err_small - 1e-9))

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.epoch_loss_replacement_pilot",
        claim_id=claim_id,
        params={
            "code_dimension_d": code_dimension_d,
            "small_reach_loss_p": small_reach_loss_p,
            "large_reach_loss_p": large_reach_loss_p,
        },
        input_digests={},
        backend_mode="SERIES_I_IB_EPOCH_PILOT",
    )

    return NeuroResult(
        value=EpochLossPilotReport(
            algorithm_id="EN-ALG-10",
            code_dimension_d=code_dimension_d,
            replacement_weight=repl,
            small_reach_loss_p=small_reach_loss_p,
            large_reach_loss_p=large_reach_loss_p,
            small_reach_optimal_error=err_small,
            large_reach_optimal_error=err_large,
            strict_epoch_gap=gap,
            empirical_error_respects_floor=respects,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Series-I-IB epoch replacement pilot."),),
        provenance=prov,
    )


def finite_history_memory_ceiling(
    *,
    n_history_labels: int,
    accessible_classical_symbols_m: int,
    claimed_empirical_accuracy: float | None = None,
    n_eval_trials: int = 100,
    claim_id: str = "EN-ALG-11",
) -> NeuroResult[HistoryMemoryCeilingReport]:
    """EN-ALG-11 (Series-I-IB History Ceiling / En02-B): Exact min(1, m/N) decoding bound."""
    if n_history_labels < 2 or accessible_classical_symbols_m < 1:
        raise ValueError("Require n_history_labels >= 2 and accessible_classical_symbols_m >= 1.")

    ceiling = min(1.0, float(accessible_classical_symbols_m) / float(n_history_labels))
    leak = False
    if claimed_empirical_accuracy is None:
        acc_lifted: NeuroLifted[float] = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
    elif not math.isfinite(claimed_empirical_accuracy):
        acc_lifted = NeuroLifted.missing(NeuroMissingReason.NON_FINITE)
    else:
        acc_lifted = NeuroLifted.of(claimed_empirical_accuracy)
        se_tol = 2.58 * math.sqrt(max(ceiling * (1.0 - ceiling), 1e-4) / max(n_eval_trials, 1))
        leak = claimed_empirical_accuracy > (ceiling + se_tol)

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.finite_history_memory_ceiling",
        claim_id=claim_id,
        params={"N": n_history_labels, "m": accessible_classical_symbols_m},
        input_digests={},
        backend_mode="SERIES_I_IB_HISTORY_CEILING",
    )

    return NeuroResult(
        value=HistoryMemoryCeilingReport(
            algorithm_id="EN-ALG-11",
            n_history_labels=n_history_labels,
            accessible_classical_symbols_m=accessible_classical_symbols_m,
            exact_success_ceiling=ceiling,
            claimed_empirical_accuracy=acc_lifted,
            side_channel_leakage_suspected=leak,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Series-I-IB finite memory ceiling."),),
        provenance=prov,
    )


def thermal_energy_reset_recovery_frontier(
    *,
    transmissivity_eta: float,
    thermal_population_q: float,
    mean_excitation_n: float = 1.0,
    cutoff_m: int = 8,
    proposed_reset_error: float = 0.20,
    claim_id: str = "EN-ALG-12",
) -> NeuroResult[ThermalRecoveryFrontierReport]:
    """EN-ALG-12 (En-Thermal-A..E / Math03-A..D): Record floor, coherent gain, cutoff tail & reset law."""
    if not (0.0 <= transmissivity_eta <= 1.0):
        raise ValueError("transmissivity_eta must lie in [0, 1].")
    if not (0.0 <= thermal_population_q <= 0.5):
        raise ValueError("thermal_population_q must lie in [0, 0.5].")
    if mean_excitation_n < 0.0 or cutoff_m < 1:
        raise ValueError("Require mean_excitation_n >= 0 and cutoff_m >= 1.")

    # En-Thermal-A: Fixed energy record fidelity = (1 + eta) / 4
    f_record = 0.25 * (1.0 + transmissivity_eta)
    # En-Thermal-B: Coherent advantage over fixed record = 0.5 * (1 - 2q) * sqrt(eta)
    coh_adv = 0.5 * (1.0 - 2.0 * thermal_population_q) * math.sqrt(transmissivity_eta)
    # En-Thermal-A threshold for coherent fidelity (f_record + coh_adv at q=0) > 1/2: eta > 3 - 2*sqrt(2)
    beats_half = (f_record + coh_adv) > 0.5
    # Math03-C: Thermal tail beyond M-1 is (N / (N + 1))^M
    tail = (
        (mean_excitation_n / (mean_excitation_n + 1.0)) ** cutoff_m
        if mean_excitation_n > 0.0
        else 0.0
    )
    # En-Thermal-E / Math03-D: Joint energy-reset-recovery feasible only when reset_error >= q
    feasible = proposed_reset_error >= (thermal_population_q - 1e-12)

    prov = NeuroProvenance(
        function="enter_neuro.grok_algorithms.thermal_energy_reset_recovery_frontier",
        claim_id=claim_id,
        params={
            "eta": transmissivity_eta,
            "q": thermal_population_q,
            "mean_n": mean_excitation_n,
            "cutoff_m": cutoff_m,
            "proposed_reset_error": proposed_reset_error,
        },
        input_digests={},
        backend_mode="EN_THERMAL_MATH03_FRONTIER",
    )

    return NeuroResult(
        value=ThermalRecoveryFrontierReport(
            algorithm_id="EN-ALG-12",
            transmissivity_eta=transmissivity_eta,
            thermal_population_q=thermal_population_q,
            fixed_energy_record_fidelity=f_record,
            coherent_advantage_over_record=coh_adv,
            beats_half_threshold_met=beats_half,
            cutoff_tail_at_m=float(tail),
            reset_budget_feasible=feasible,
        ),
        flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "En-Thermal / Math03 frontier."),),
        provenance=prov,
    )
