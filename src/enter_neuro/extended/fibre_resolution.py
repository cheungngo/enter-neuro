"""EN-ALG-73 (NFRE) and EN-ALG-25 (Minimal Observable Supply — Coeff-Supply-A)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from enter_neuro._version import BAR_INCREMENT
from enter_neuro.extended.contracts import (
    EvidenceDimensionStatus,
    ProvenanceClass,
    build_extended_result_envelope,
)


@dataclass(frozen=True)
class FibreResolutionResult:
    """EN-ALG-73 result matching Section 15.2 reference contract."""

    selected: tuple[int, ...]
    total_cost: float
    weighted_resolution: float
    fully_resolved: int
    partially_resolved: int
    unresolved: int
    coverage_count: tuple[int, ...]
    optimality_certified: bool = False
    population_identifiability_certified: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-73",
            "selected": list(self.selected),
            "total_cost": self.total_cost,
            "weighted_resolution": self.weighted_resolution,
            "fully_resolved": self.fully_resolved,
            "partially_resolved": self.partially_resolved,
            "unresolved": self.unresolved,
            "coverage_count": list(self.coverage_count),
            "optimality_certified": self.optimality_certified,
            "population_identifiability_certified": self.population_identifiability_certified,
            "bar_increment": self.bar_increment,
        }

    def to_envelope(self, *, budget: float | None = None) -> dict[str, Any]:
        params = {"budget": budget} if budget is not None else {}
        status = (
            EvidenceDimensionStatus.PASSED_DECLARED_TEST
            if self.unresolved == 0
            else EvidenceDimensionStatus.PARTIAL
        )
        return build_extended_result_envelope(
            algorithm_id="EN-ALG-73",
            results=self.to_dict(),
            parameters=params,
            assumptions=(
                "finite_declared_candidate_set",
                "declared_separation_thresholds",
                "positive_measurement_costs",
                "independent_final_evaluation",
            ),
            limitations=(
                "greedy_solution_not_necessarily_optimal",
                "finite_sample_resolution_only",
                "distinct_measurements_not_necessarily_independent",
            ),
            provenance_class=ProvenanceClass.ORIGINAL_PROPOSAL,
            documentary_sources=("Coeff-Supply-A", "Big-Obs-Fibre-A", "Fibre-Res-A"),
            identifiability_status=status,
        )


def neural_fibre_resolution_engine(
    separation: np.ndarray,
    costs: np.ndarray,
    *,
    budget: float,
    weights: np.ndarray | None = None,
    required: np.ndarray | None = None,
    failure_groups: Sequence[str] | None = None,
) -> FibreResolutionResult:
    """EN-ALG-73 (NFRE): Greedy weighted multicoverage for unresolved observation pairs.

    Matches Section 15.2 & 15.3 deterministic tie-breaking; optionally enforces distinct
    `failure_groups` so redundant coverage counts only across distinct failure modes.
    """
    raw = np.asarray(separation)
    if raw.ndim != 2:
        raise ValueError("separation must be a 2D matrix")
    if not np.isin(raw, [0, 1, False, True]).all():
        raise ValueError("separation must be binary")

    A = raw.astype(bool)
    n_pairs, n_measurements = A.shape
    costs_arr = np.asarray(costs, dtype=float)
    if costs_arr.shape != (n_measurements,):
        raise ValueError("Invalid cost vector")
    if not np.isfinite(costs_arr).all() or np.any(costs_arr <= 0.0):
        raise ValueError("Costs must be finite and positive")
    if not np.isfinite(budget) or budget < 0.0:
        raise ValueError("Invalid budget")

    if weights is None:
        weights_arr = np.ones(n_pairs, dtype=float)
    else:
        weights_arr = np.asarray(weights, dtype=float)
    if weights_arr.shape != (n_pairs,):
        raise ValueError("Invalid weights")
    if not np.isfinite(weights_arr).all() or np.any(weights_arr < 0.0):
        raise ValueError("Invalid weights")
    if n_pairs > 0 and float(weights_arr.sum()) <= 0.0:
        raise ValueError("At least one positive weight required")

    if required is None:
        req_arr = np.ones(n_pairs, dtype=float)
    else:
        req_arr = np.asarray(required, dtype=float)
    if req_arr.shape != (n_pairs,):
        raise ValueError("Invalid requirements")
    if (
        not np.isfinite(req_arr).all()
        or np.any(req_arr < 1.0)
        or np.any(req_arr != np.floor(req_arr))
    ):
        raise ValueError("Requirements must be positive integers")

    if failure_groups is not None and len(failure_groups) != n_measurements:
        raise ValueError("failure_groups length must match number of measurements")

    coverage = np.zeros(n_pairs, dtype=int)
    covered_groups: list[set[str]] = [set() for _ in range(n_pairs)]
    selected: list[int] = []
    remaining = set(range(n_measurements))
    spent = 0.0

    while remaining:
        best_index: int | None = None
        best_ratio = 0.0
        current = np.minimum(coverage / req_arr, 1.0) if n_pairs > 0 else np.zeros(0)

        for j in sorted(remaining):
            if spent + float(costs_arr[j]) > budget + 1e-12:
                continue
            if failure_groups is None:
                inc = A[:, j].astype(int)
            else:
                grp = str(failure_groups[j])
                inc = np.asarray(
                    [1 if (A[u, j] and grp not in covered_groups[u]) else 0 for u in range(n_pairs)],
                    dtype=int,
                )
            proposed = coverage + inc
            next_cov = np.minimum(proposed / req_arr, 1.0) if n_pairs > 0 else np.zeros(0)
            gain = float(np.dot(weights_arr, next_cov - current)) if n_pairs > 0 else 0.0
            ratio = gain / float(costs_arr[j])
            if ratio > best_ratio + 1e-15:
                best_ratio = ratio
                best_index = j

        if best_index is None:
            break

        selected.append(best_index)
        remaining.remove(best_index)
        if failure_groups is None:
            coverage = coverage + A[:, best_index].astype(int)
        else:
            grp = str(failure_groups[best_index])
            for u in range(n_pairs):
                if A[u, best_index] and grp not in covered_groups[u]:
                    covered_groups[u].add(grp)
                    coverage[u] += 1
        spent += float(costs_arr[best_index])

    fraction = np.minimum(coverage / req_arr, 1.0) if n_pairs > 0 else np.zeros(0)
    resolution = float(np.dot(weights_arr, fraction) / float(weights_arr.sum())) if n_pairs > 0 else 1.0

    return FibreResolutionResult(
        selected=tuple(selected),
        total_cost=spent,
        weighted_resolution=resolution,
        fully_resolved=int(np.sum(coverage >= req_arr)) if n_pairs > 0 else 0,
        partially_resolved=int(np.sum((coverage > 0) & (coverage < req_arr))) if n_pairs > 0 else 0,
        unresolved=int(np.sum(coverage == 0)) if n_pairs > 0 else 0,
        coverage_count=tuple(int(v) for v in coverage),
        optimality_certified=False,
        population_identifiability_certified=False,
    )


@dataclass(frozen=True)
class MinimalObservableSupplyResult:
    """EN-ALG-25 (Coeff-Supply-A): Minimum-cost separating measurement supply."""

    unresolved_pairs_before: int
    selected_indices: tuple[int, ...]
    selected_observables: tuple[str, ...]
    total_cost: float
    unresolved_pairs_after: int
    fully_resolved: bool
    selection_method: str
    optimality_certified: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-25",
            "unresolved_pairs_before": self.unresolved_pairs_before,
            "selected_indices": list(self.selected_indices),
            "selected_observables": list(self.selected_observables),
            "total_cost": self.total_cost,
            "unresolved_pairs_after": self.unresolved_pairs_after,
            "fully_resolved": self.fully_resolved,
            "selection_method": self.selection_method,
            "optimality_certified": self.optimality_certified,
            "bar_increment": self.bar_increment,
        }

    def to_envelope(self) -> dict[str, Any]:
        return build_extended_result_envelope(
            algorithm_id="EN-ALG-25",
            results=self.to_dict(),
            assumptions=("finite_state_set", "declared_epsilon_thresholds", "positive_costs"),
            limitations=("finite_dataset_separation_is_not_population_identifiability",),
            provenance_class=ProvenanceClass.DOCUMENTARY_TRANSFER,
            documentary_sources=("Coeff-Supply-A",),
            identifiability_status=(
                EvidenceDimensionStatus.PASSED_DECLARED_TEST
                if self.fully_resolved
                else EvidenceDimensionStatus.PARTIAL
            ),
        )


def minimal_observable_supply(
    base_observations: np.ndarray,
    targets: np.ndarray,
    candidate_observations: Sequence[np.ndarray],
    costs: np.ndarray,
    *,
    epsilon_base: float = 0.20,
    tau_target: float = 0.50,
    candidate_epsilons: Sequence[float] | float = 0.20,
    observable_names: Sequence[str] | None = None,
    exact_max_candidates: int = 16,
) -> MinimalObservableSupplyResult:
    """EN-ALG-25 (Coeff-Supply-A): Least-cost additional observables resolving base fibre collisions."""
    O0 = np.asarray(base_observations, dtype=float)
    if O0.ndim == 1:
        O0 = O0.reshape(-1, 1)
    T = np.asarray(targets, dtype=float)
    if T.ndim == 1:
        T = T.reshape(-1, 1)
    n = O0.shape[0]
    m = len(candidate_observations)
    if T.shape[0] != n or m == 0:
        raise ValueError("base_observations, targets, and non-empty candidate_observations must align")
    if not (np.isfinite(O0).all() and np.isfinite(T).all()):
        raise ValueError("Non-finite base observations or targets")

    costs_arr = np.asarray(costs, dtype=float)
    if costs_arr.shape != (m,) or not np.isfinite(costs_arr).all() or np.any(costs_arr <= 0.0):
        raise ValueError("costs must be finite positive vector matching candidate_observations")

    if isinstance(candidate_epsilons, (int, float)):
        eps_list = [float(candidate_epsilons)] * m
    else:
        eps_list = [float(e) for e in candidate_epsilons]
        if len(eps_list) != m:
            raise ValueError("candidate_epsilons length must match candidate_observations")

    names = (
        tuple(str(nm) for nm in observable_names)
        if observable_names is not None
        else tuple(f"observable_{j}" for j in range(m))
    )
    if len(names) != m:
        raise ValueError("observable_names length mismatch")

    cand_mats: list[np.ndarray] = []
    for c_obs in candidate_observations:
        cm = np.asarray(c_obs, dtype=float)
        if cm.ndim == 1:
            cm = cm.reshape(-1, 1)
        if cm.shape[0] != n or not np.isfinite(cm).all():
            raise ValueError("Candidate observation row count mismatch or non-finite values")
        cand_mats.append(cm)

    # Identify unresolved pairs U: d_0 <= epsilon_base AND d_T > tau_target
    unresolved_pairs: list[tuple[int, int]] = []
    for i in range(n):
        for k in range(i + 1, n):
            d0 = float(np.linalg.norm(O0[i] - O0[k]))
            dt = float(np.linalg.norm(T[i] - T[k]))
            if d0 <= epsilon_base and dt > tau_target:
                unresolved_pairs.append((i, k))

    n_u = len(unresolved_pairs)
    if n_u == 0:
        return MinimalObservableSupplyResult(
            unresolved_pairs_before=0,
            selected_indices=(),
            selected_observables=(),
            total_cost=0.0,
            unresolved_pairs_after=0,
            fully_resolved=True,
            selection_method="already_resolved",
            optimality_certified=True,
        )

    sep = np.zeros((n_u, m), dtype=int)
    for u_idx, (i, k) in enumerate(unresolved_pairs):
        for j in range(m):
            dj = float(np.linalg.norm(cand_mats[j][i] - cand_mats[j][k]))
            if dj > eps_list[j]:
                sep[u_idx, j] = 1

    # Check maximum achievable coverage across all candidates combined
    coverable_mask = np.any(sep == 1, axis=1)
    max_coverable = int(np.count_nonzero(coverable_mask))

    if m <= exact_max_candidates and max_coverable > 0:
        # Exact branch-and-bound over 2^m subsets maximizing resolved count, then minimizing cost
        sep_sub = sep[coverable_mask]  # [max_coverable, m]
        # Bitmask representation for fast exact hitting set
        col_masks = [0] * m
        for j in range(m):
            mask_j = 0
            for r_idx in range(max_coverable):
                if sep_sub[r_idx, j] == 1:
                    mask_j |= 1 << r_idx
            col_masks[j] = mask_j
        full_mask = (1 << max_coverable) - 1

        best_cost = float("inf")
        best_subset: tuple[int, ...] = ()

        order = sorted(range(m), key=lambda idx: float(costs_arr[idx]))
        suffix_union = [0] * (m + 1)
        for pos in range(m - 1, -1, -1):
            suffix_union[pos] = suffix_union[pos + 1] | col_masks[order[pos]]

        def _dfs(pos: int, covered: int, cur_cost: float, chosen: list[int]) -> None:
            nonlocal best_cost, best_subset
            if cur_cost >= best_cost - 1e-12:
                return
            if covered == full_mask:
                best_cost = cur_cost
                best_subset = tuple(sorted(chosen))
                return
            if pos >= m or (covered | suffix_union[pos]) != full_mask:
                return
            j_idx = order[pos]
            if (covered | col_masks[j_idx]) != covered:
                chosen.append(j_idx)
                _dfs(pos + 1, covered | col_masks[j_idx], cur_cost + float(costs_arr[j_idx]), chosen)
                chosen.pop()
            _dfs(pos + 1, covered, cur_cost, chosen)

        _dfs(0, 0, 0.0, [])
        unresolved_after = n_u - max_coverable
        return MinimalObservableSupplyResult(
            unresolved_pairs_before=n_u,
            selected_indices=best_subset,
            selected_observables=tuple(names[j] for j in best_subset),
            total_cost=float(sum(float(costs_arr[j]) for j in best_subset)),
            unresolved_pairs_after=unresolved_after,
            fully_resolved=(unresolved_after == 0),
            selection_method="exact_branch_and_bound",
            optimality_certified=(unresolved_after == 0),
        )

    # Fallback weighted greedy hitting set via NFRE with unbounded budget
    nfre = neural_fibre_resolution_engine(sep, costs_arr, budget=float(np.sum(costs_arr)) + 1.0)
    return MinimalObservableSupplyResult(
        unresolved_pairs_before=n_u,
        selected_indices=nfre.selected,
        selected_observables=tuple(names[j] for j in nfre.selected),
        total_cost=nfre.total_cost,
        unresolved_pairs_after=nfre.unresolved,
        fully_resolved=(nfre.unresolved == 0),
        selection_method="weighted_greedy",
        optimality_certified=False,
    )
