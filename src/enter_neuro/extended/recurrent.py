"""EN-ALG-43 (Recurrent Perturbation Certificate) and EN-ALG-46 (Rule Switch Observability)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from enter_neuro._version import BAR_INCREMENT


@dataclass(frozen=True)
class RecurrentPerturbationCertificateResult:
    """EN-ALG-43 (Psy03-C): Certified recurrent perturbation bound across horizon T."""

    horizon_t: int
    lipschitz_h: float
    lipschitz_x: float
    input_eps: float
    initial_state_delta0: float
    certified_upper_bound: float
    stability_regime: str
    empirical_max_deviation: float | None = None
    bound_holds_empirically: bool = True
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-43",
            "horizon_t": self.horizon_t,
            "lipschitz_h": self.lipschitz_h,
            "lipschitz_x": self.lipschitz_x,
            "input_eps": self.input_eps,
            "initial_state_delta0": self.initial_state_delta0,
            "certified_upper_bound": self.certified_upper_bound,
            "stability_regime": self.stability_regime,
            "empirical_max_deviation": self.empirical_max_deviation,
            "bound_holds_empirically": self.bound_holds_empirically,
            "bar_increment": self.bar_increment,
        }


def recurrent_perturbation_certificate(
    *,
    lipschitz_h: float,
    lipschitz_x: float,
    horizon_t: int,
    input_eps: float,
    initial_state_delta0: float = 0.0,
    empirical_max_deviation: float | None = None,
) -> RecurrentPerturbationCertificateResult:
    """EN-ALG-43 (Psy03-C): Exact analytical recurrent perturbation bound for L_h != 1 and L_h == 1."""
    if (
        not all(math.isfinite(v) for v in (lipschitz_h, lipschitz_x, input_eps, initial_state_delta0))
        or lipschitz_h < 0.0
        or lipschitz_x < 0.0
        or input_eps < 0.0
        or initial_state_delta0 < 0.0
        or horizon_t < 1
    ):
        raise ValueError("Invalid recurrent Lipschitz parameters or horizon_t")

    if abs(lipschitz_h - 1.0) <= 1e-12:
        bound = initial_state_delta0 + float(horizon_t) * lipschitz_x * input_eps
        regime = "MARGINAL_UNIT_LIPSCHITZ_LINEAR_GROWTH"
    else:
        lh_t = lipschitz_h ** horizon_t
        geom = (1.0 - lh_t) / (1.0 - lipschitz_h)
        bound = (lh_t * initial_state_delta0) + (lipschitz_x * input_eps * geom)
        regime = (
            "CONTRACTIVE_UNIFORMLY_BOUNDED"
            if lipschitz_h < 1.0
            else "EXPANSIVE_EXPONENTIAL_SENSITIVITY"
        )

    holds = True
    if empirical_max_deviation is not None:
        if not math.isfinite(empirical_max_deviation) or empirical_max_deviation < 0.0:
            raise ValueError("empirical_max_deviation must be finite and non-negative")
        holds = empirical_max_deviation <= (bound + 1e-9)

    return RecurrentPerturbationCertificateResult(
        horizon_t=horizon_t,
        lipschitz_h=lipschitz_h,
        lipschitz_x=lipschitz_x,
        input_eps=input_eps,
        initial_state_delta0=initial_state_delta0,
        certified_upper_bound=float(bound),
        stability_regime=regime,
        empirical_max_deviation=empirical_max_deviation,
        bound_holds_empirically=holds,
    )


@dataclass(frozen=True)
class RuleSwitchObservabilityResult:
    """EN-ALG-46 (Psy03-D): Latent rule identification ceiling vs output prediction ceiling."""

    bayes_rule_identification_ceiling: float
    no_cue_accuracy: float
    historical_context_accuracy: float
    explicit_cue_accuracy: float
    oracle_rule_accuracy: float
    functionally_duplicate_rule_pairs: int
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-46",
            "bayes_rule_identification_ceiling": self.bayes_rule_identification_ceiling,
            "no_cue_accuracy": self.no_cue_accuracy,
            "historical_context_accuracy": self.historical_context_accuracy,
            "explicit_cue_accuracy": self.explicit_cue_accuracy,
            "oracle_rule_accuracy": self.oracle_rule_accuracy,
            "functionally_duplicate_rule_pairs": self.functionally_duplicate_rule_pairs,
            "bar_increment": self.bar_increment,
        }


def rule_switch_observability(
    rule_input_output_table: np.ndarray,
    *,
    no_cue_accuracy: float,
    historical_context_accuracy: float,
    explicit_cue_accuracy: float,
    oracle_rule_accuracy: float,
) -> RuleSwitchObservabilityResult:
    """EN-ALG-46 (Psy03-D): Compute uniform-prior rule Bayes ceiling A_R* from [n_rules, n_inputs] table."""
    tbl = np.asarray(rule_input_output_table)
    if tbl.ndim != 2 or tbl.shape[0] < 2 or tbl.shape[1] < 1:
        raise ValueError("rule_input_output_table must be 2D [n_rules >= 2, n_inputs >= 1]")

    n_rules, n_inputs = tbl.shape
    # Detect functionally identical rules
    dup_pairs = 0
    for r1 in range(n_rules):
        for r2 in range(r1 + 1, n_rules):
            if np.array_equal(tbl[r1], tbl[r2]):
                dup_pairs += 1

    # Under uniform rule & input prior, given single observation (x, y), max posterior over r is 1 / |{r : f_r(x)=y}|,
    # so E[max_r P(R=r | X, Y)] = (1 / (n_rules * n_inputs)) * sum_x (# distinct outputs at x)
    distinct_sum = sum(len(set(tbl[:, x_idx].tolist())) for x_idx in range(n_inputs))
    a_r_star = float(distinct_sum / float(n_rules * n_inputs))

    return RuleSwitchObservabilityResult(
        bayes_rule_identification_ceiling=a_r_star,
        no_cue_accuracy=float(no_cue_accuracy),
        historical_context_accuracy=float(historical_context_accuracy),
        explicit_cue_accuracy=float(explicit_cue_accuracy),
        oracle_rule_accuracy=float(oracle_rule_accuracy),
        functionally_duplicate_rule_pairs=dup_pairs,
    )
