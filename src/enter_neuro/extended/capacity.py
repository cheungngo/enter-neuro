"""EN-ALG-55 (Tail Budget), EN-ALG-56 (Codebook Capacity), and EN-ALG-75 (256-Subset Shapley Ablation)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from enter_neuro._version import BAR_INCREMENT


@dataclass(frozen=True)
class RepresentationTailBudgetResult:
    """EN-ALG-55 (Math03-C): Empirical spectral tail T(k) = sum_{i > k} p_i and k_min(epsilon)."""

    epsilon_budget: float
    k_min_retained: int
    total_components: int
    tail_at_k_min: float
    compression_ratio: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-55",
            "epsilon_budget": self.epsilon_budget,
            "k_min_retained": self.k_min_retained,
            "total_components": self.total_components,
            "tail_at_k_min": self.tail_at_k_min,
            "compression_ratio": self.compression_ratio,
            "bar_increment": self.bar_increment,
        }


def representation_tail_budget(
    spectral_weights: np.ndarray,
    *,
    epsilon: float = 0.05,
) -> RepresentationTailBudgetResult:
    """EN-ALG-55 (Math03-C): Minimal retained dimension k_min(epsilon) such that T(k) <= epsilon."""
    w = np.asarray(spectral_weights, dtype=float).reshape(-1)
    if w.size == 0 or not np.isfinite(w).all() or np.any(w < 0.0) or float(w.sum()) <= 0.0:
        raise ValueError("spectral_weights must be finite nonnegative with positive total mass")
    if not math.isfinite(epsilon) or not (0.0 <= epsilon < 1.0):
        raise ValueError("epsilon must lie in [0, 1)")

    p = np.sort(w)[::-1] / float(w.sum())
    cum = np.cumsum(p)
    tails = np.maximum(0.0, 1.0 - cum)
    hits = np.flatnonzero(tails <= epsilon + 1e-12)
    k_min = int(hits[0] + 1) if hits.size > 0 else int(p.size)
    tail_val = float(tails[k_min - 1])

    return RepresentationTailBudgetResult(
        epsilon_budget=float(epsilon),
        k_min_retained=k_min,
        total_components=int(p.size),
        tail_at_k_min=tail_val,
        compression_ratio=float(p.size / float(k_min)),
    )


def codebook_effective_capacity(
    token_ids: np.ndarray,
    *,
    codebook_size: int = 4096,
) -> dict[str, Any]:
    """EN-ALG-56 (Section 15.4 reference contract): Single-codebook or 8-codebook empirical capacity."""
    ids = np.asarray(token_ids)
    if (
        isinstance(codebook_size, bool)
        or not isinstance(codebook_size, (int, np.integer))
        or codebook_size < 1
    ):
        raise ValueError("Invalid codebook size")
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Token IDs must be integers")

    if ids.ndim == 1:
        if ids.size == 0:
            raise ValueError("Expected a non-empty ID vector")
        if np.any(ids < 0) or np.any(ids >= codebook_size):
            raise ValueError("Token ID outside codebook")

        counts = np.bincount(ids.astype(np.int64), minlength=int(codebook_size))
        probs = counts / float(counts.sum())
        probs = probs[probs > 0.0]
        entropy_bits = float(-np.sum(probs * np.log2(probs)))
        effective_entries = float(2.0 ** entropy_bits)

        return {
            "algorithm_id": "EN-ALG-56",
            "sample_count": int(ids.size),
            "codebook_size": int(codebook_size),
            "observed_entries": int(np.count_nonzero(counts)),
            "entropy_bits": entropy_bits,
            "effective_entries": effective_entries,
            "effective_utilization": float(effective_entries / float(codebook_size)),
            "estimator": "empirical_plugin",
            "bias_corrected": False,
            "bar_increment": BAR_INCREMENT,
        }

    if ids.ndim == 2 and ids.shape[0] > 0 and ids.shape[1] >= 1:
        if np.any(ids < 0) or np.any(ids >= codebook_size):
            raise ValueError("Token ID outside codebook")
        n_tok, n_cb = ids.shape
        per_cb = [codebook_effective_capacity(ids[:, c], codebook_size=codebook_size) for c in range(n_cb)]
        sum_h = float(sum(item["entropy_bits"] for item in per_cb))
        # Empirical tuple entropy lower/plug-in diagnostic (flagged for finite-sample sparsity)
        _, tuple_counts = np.unique(ids, axis=0, return_counts=True)
        p_tup = tuple_counts / float(n_tok)
        h_joint_plugin = float(-np.sum(p_tup * np.log2(p_tup)))
        nominal_bits = float(n_cb * math.log2(float(codebook_size)))
        return {
            "algorithm_id": "EN-ALG-56",
            "sample_count": int(n_tok),
            "n_codebooks": int(n_cb),
            "codebook_size": int(codebook_size),
            "nominal_joint_capacity_bits": nominal_bits,
            "marginal_entropy_sum_bits": sum_h,
            "joint_tuple_plugin_entropy_bits": h_joint_plugin,
            "plugin_total_correlation_bits": max(0.0, sum_h - h_joint_plugin),
            "per_codebook": per_cb,
            "sparse_alphabet_warning": bool(n_tok < (codebook_size * n_cb)),
            "bar_increment": BAR_INCREMENT,
        }

    raise ValueError("Expected non-empty 1D [N] or 2D [N, C] integer token_ids")


@dataclass(frozen=True)
class CounterfactualCodebookAblationResult:
    """EN-ALG-75 (CCA): Exact 2^C subset lattice and Shapley codebook attribution."""

    n_codebooks: int
    n_subsets_evaluated: int
    ablation_mode: str
    empty_subset_score: float
    full_set_score: float
    shapley_values: tuple[float, ...]
    pairwise_interactions: tuple[tuple[float, ...], ...]
    minimal_sufficient_subset: tuple[int, ...]
    sufficiency_tolerance: float
    shapley_efficiency_residual: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-75",
            "n_codebooks": self.n_codebooks,
            "n_subsets_evaluated": self.n_subsets_evaluated,
            "ablation_mode": self.ablation_mode,
            "empty_subset_score": self.empty_subset_score,
            "full_set_score": self.full_set_score,
            "shapley_values": list(self.shapley_values),
            "pairwise_interactions": [list(r) for r in self.pairwise_interactions],
            "minimal_sufficient_subset": list(self.minimal_sufficient_subset),
            "sufficiency_tolerance": self.sufficiency_tolerance,
            "shapley_efficiency_residual": self.shapley_efficiency_residual,
            "bar_increment": self.bar_increment,
        }


def counterfactual_codebook_ablation(
    subset_value_fn: Callable[[tuple[int, ...]], float],
    *,
    n_codebooks: int = 8,
    ablation_mode: str = "REFITTED_DECODER_SUBSET",
    sufficiency_tolerance: float = 0.02,
) -> CounterfactualCodebookAblationResult:
    """EN-ALG-75 (CCA): Exhaustive 2^n (2^8 = 256) subset evaluation & exact Shapley/Grabisch indices."""
    if not (1 <= n_codebooks <= 10):
        raise ValueError("Exact subset lattice supports 1 <= n_codebooks <= 10 (default 8 -> 256 subsets)")
    if ablation_mode not in ("FIXED_DECODER_ABLATION", "REFITTED_DECODER_SUBSET"):
        raise ValueError("ablation_mode must be FIXED_DECODER_ABLATION or REFITTED_DECODER_SUBSET")

    total_masks = 1 << n_codebooks
    v_table = np.empty(total_masks, dtype=float)
    popcounts = np.empty(total_masks, dtype=int)
    for mask in range(total_masks):
        subset = tuple(i for i in range(n_codebooks) if (mask & (1 << i)))
        popcounts[mask] = len(subset)
        val = float(subset_value_fn(subset))
        if not math.isfinite(val):
            raise ValueError(f"Non-finite coalition score for subset {subset}")
        v_table[mask] = val

    fact = [math.factorial(k) for k in range(n_codebooks + 1)]
    n_fact = float(fact[n_codebooks])

    # Exact Shapley values phi_i
    shapley = np.zeros(n_codebooks, dtype=float)
    for i in range(n_codebooks):
        bit_i = 1 << i
        acc = 0.0
        for mask in range(total_masks):
            if mask & bit_i:
                continue
            s_len = int(popcounts[mask])
            w = float(fact[s_len] * fact[n_codebooks - s_len - 1]) / n_fact
            acc += w * float(v_table[mask | bit_i] - v_table[mask])
        shapley[i] = acc

    # Exact Grabisch-Roubens pairwise Shapley interaction index I_{ij}
    inter = np.zeros((n_codebooks, n_codebooks), dtype=float)
    if n_codebooks >= 2:
        denom_pair = float(fact[n_codebooks - 1])
        for i in range(n_codebooks):
            for j in range(i + 1, n_codebooks):
                bi = 1 << i
                bj = 1 << j
                acc_ij = 0.0
                for mask in range(total_masks):
                    if (mask & bi) or (mask & bj):
                        continue
                    s_len = int(popcounts[mask])
                    w_ij = float(fact[s_len] * fact[n_codebooks - s_len - 2]) / denom_pair
                    delta_ij = (
                        v_table[mask | bi | bj]
                        - v_table[mask | bi]
                        - v_table[mask | bj]
                        + v_table[mask]
                    )
                    acc_ij += w_ij * float(delta_ij)
                inter[i, j] = acc_ij
                inter[j, i] = acc_ij

    v_empty = float(v_table[0])
    v_full = float(v_table[total_masks - 1])
    eff_res = abs(float(np.sum(shapley)) - (v_full - v_empty))

    # Minimum-cardinality subset achieving >= v_full - sufficiency_tolerance (tie-break: highest score)
    best_mask = total_masks - 1
    best_card = n_codebooks + 1
    best_val = -float("inf")
    for mask in range(total_masks):
        val = float(v_table[mask])
        card = int(popcounts[mask])
        if val >= v_full - sufficiency_tolerance - 1e-12:
            if card < best_card or (card == best_card and val > best_val):
                best_card = card
                best_val = val
                best_mask = mask

    min_subset = tuple(i for i in range(n_codebooks) if (best_mask & (1 << i)))

    return CounterfactualCodebookAblationResult(
        n_codebooks=n_codebooks,
        n_subsets_evaluated=total_masks,
        ablation_mode=ablation_mode,
        empty_subset_score=v_empty,
        full_set_score=v_full,
        shapley_values=tuple(float(x) for x in shapley),
        pairwise_interactions=tuple(tuple(float(inter[r, c]) for c in range(n_codebooks)) for r in range(n_codebooks)),
        minimal_sufficient_subset=min_subset,
        sufficiency_tolerance=float(sufficiency_tolerance),
        shapley_efficiency_residual=eff_res,
    )
