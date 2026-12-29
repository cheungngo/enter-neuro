"""EN-ALG-74 (Token Information Survival Atlas) and EN-ALG-76 (Cross-Scale Observability Frontier)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from enter_neuro._version import BAR_INCREMENT


@dataclass(frozen=True)
class TokenInformationSurvivalAtlasResult:
    """EN-ALG-74 (TISA): Predictive gain G_{kj} and survival ratio S_{kj} = G_{kj} / G_{raw, j}."""

    stage_names: tuple[str, ...]
    task_names: tuple[str, ...]
    predictive_gains: dict[str, dict[str, float]]
    survival_ratios: dict[str, dict[str, float | str]]
    bottleneck_stage_per_task: dict[str, str]
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-74",
            "stage_names": list(self.stage_names),
            "task_names": list(self.task_names),
            "predictive_gains": self.predictive_gains,
            "survival_ratios": self.survival_ratios,
            "bottleneck_stage_per_task": self.bottleneck_stage_per_task,
            "bar_increment": self.bar_increment,
        }


def token_information_survival_atlas(
    baseline_task_risks: Mapping[str, float],
    stage_task_risks: Mapping[str, Mapping[str, float]],
    *,
    ordered_stages: Sequence[str],
    min_raw_gain_floor: float = 1e-4,
) -> TokenInformationSurvivalAtlasResult:
    """EN-ALG-74 (TISA): Map held-out predictive gain across raw -> continuous -> PQ -> pooled stages."""
    if len(ordered_stages) < 2 or not baseline_task_risks:
        raise ValueError("Require >= 2 ordered_stages and non-empty baseline_task_risks")

    stages = tuple(str(s) for s in ordered_stages)
    tasks = tuple(sorted(str(t) for t in baseline_task_risks))
    raw_stage = stages[0]

    gains: dict[str, dict[str, float]] = {t: {} for t in tasks}
    ratios: dict[str, dict[str, float | str]] = {t: {} for t in tasks}
    bottlenecks: dict[str, str] = {}

    for t in tasks:
        r0 = float(baseline_task_risks[t])
        for st in stages:
            if st not in stage_task_risks or t not in stage_task_risks[st]:
                raise KeyError(f"Missing risk for stage={st!r}, task={t!r}")
            gains[t][st] = r0 - float(stage_task_risks[st][t])

        g_raw = gains[t][raw_stage]
        for st in stages:
            if g_raw > min_raw_gain_floor:
                ratios[t][st] = float(gains[t][st] / g_raw)
            else:
                ratios[t][st] = "BASELINE_GAIN_NON_POSITIVE"

        # Identify consecutive stage transition with largest predictive gain drop
        worst_drop = -float("inf")
        worst_st = stages[-1]
        for idx in range(len(stages) - 1):
            drop = gains[t][stages[idx]] - gains[t][stages[idx + 1]]
            if drop > worst_drop:
                worst_drop = drop
                worst_st = f"{stages[idx]}->{stages[idx + 1]}"
        bottlenecks[t] = worst_st

    return TokenInformationSurvivalAtlasResult(
        stage_names=stages,
        task_names=tasks,
        predictive_gains=gains,
        survival_ratios=ratios,
        bottleneck_stage_per_task=bottlenecks,
    )


@dataclass(frozen=True)
class CrossScaleObservabilityFrontierResult:
    """EN-ALG-76 (CSOF): 5-objective (risk, ambiguity, storage, latency, instability) Pareto frontier."""

    config_names: tuple[str, ...]
    pareto_optimal_indices: tuple[int, ...]
    pareto_optimal_configs: tuple[str, ...]
    dominated_indices: tuple[int, ...]
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-76",
            "config_names": list(self.config_names),
            "pareto_optimal_indices": list(self.pareto_optimal_indices),
            "pareto_optimal_configs": list(self.pareto_optimal_configs),
            "dominated_indices": list(self.dominated_indices),
            "bar_increment": self.bar_increment,
        }


def cross_scale_observability_frontier(
    objective_vectors_v: np.ndarray,
    *,
    config_names: Sequence[str] | None = None,
) -> CrossScaleObservabilityFrontierResult:
    """EN-ALG-76 (CSOF): Extract exact non-dominated configurations minimizing V(q) componentwise."""
    V = np.asarray(objective_vectors_v, dtype=float)
    if V.ndim != 2 or V.shape[0] < 1 or V.shape[1] < 2 or not np.isfinite(V).all():
        raise ValueError("objective_vectors_v [M >= 1, K >= 2] must be finite")

    m = V.shape[0]
    names = (
        tuple(str(c) for c in config_names)
        if config_names is not None
        else tuple(f"config_{i}" for i in range(m))
    )
    if len(names) != m:
        raise ValueError("config_names length mismatch")

    pareto: list[int] = []
    dom: list[int] = []
    for i in range(m):
        is_dom = False
        for j in range(m):
            if i == j:
                continue
            if np.all(V[j] <= V[i]) and np.any(V[j] < V[i]):
                is_dom = True
                break
        if is_dom:
            dom.append(i)
        else:
            pareto.append(i)

    return CrossScaleObservabilityFrontierResult(
        config_names=names,
        pareto_optimal_indices=tuple(pareto),
        pareto_optimal_configs=tuple(names[i] for i in pareto),
        dominated_indices=tuple(dom),
    )
