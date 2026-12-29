"""Tests for EN-ALG-55, 56, 74, 75, 76 Capacity, Shapley Ablation & Survival Atlas (SYN-14, SYN-19)."""

from __future__ import annotations

import numpy as np
import pytest
import enter_neuro as en


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_section_19_1_codebook_capacity_properties_and_tail_budget() -> None:
    # Section 19.1 exact property checks
    const_cap = en.codebook_effective_capacity(np.zeros(100, dtype=int))
    _expect(const_cap["entropy_bits"] == 0.0 and const_cap["effective_entries"] == 1.0, f"Unexpected const cap: {const_cap}")

    unif_cap = en.codebook_effective_capacity(np.arange(4096, dtype=int))
    _expect(np.isclose(unif_cap["entropy_bits"], 12.0) and np.isclose(unif_cap["effective_utilization"], 1.0), f"Unexpected uniform cap: {unif_cap}")

    with pytest.raises(ValueError):
        _ = en.codebook_effective_capacity(np.array([4096], dtype=int))

    # 2D 8-codebook duplicate columns -> high total correlation
    col = np.arange(128, dtype=int)
    dup_2d = np.column_stack([col for _ in range(8)])
    cap_2d = en.codebook_effective_capacity(dup_2d, codebook_size=4096)
    _expect(cap_2d["nominal_joint_capacity_bits"] == 96.0, "8 x 4096 nominal capacity must equal 96 bits")
    _expect(np.isclose(cap_2d["joint_tuple_plugin_entropy_bits"], 7.0), "Identical 8 columns of 128 symbols have 7 bits joint entropy")
    _expect(np.isclose(cap_2d["plugin_total_correlation_bits"], 49.0), "Total correlation must be 8*7 - 7 = 49 bits")

    # EN-ALG-55: Tail budget
    tb = en.representation_tail_budget(np.array([0.50, 0.30, 0.16, 0.03, 0.01]), epsilon=0.05)
    _expect(tb.k_min_retained == 3 and tb.tail_at_k_min <= 0.05 + 1e-12, f"Expected k_min=3: {tb}")


def test_syn14_counterfactual_codebook_ablation_and_syn19_survival_atlas_and_frontier() -> None:
    # SYN-14: 8 codebooks where codebooks 4..7 are completely dead (0 contribution),
    # and codebooks 0 & 1 have +0.10 pairwise synergy
    base = (0.30, 0.25, 0.20, 0.15, 0.0, 0.0, 0.0, 0.0)

    def _coalition(sub: tuple[int, ...]) -> float:
        return sum(base[i] for i in sub) + (0.10 if (0 in sub and 1 in sub) else 0.0)

    cca = en.counterfactual_codebook_ablation(_coalition, n_codebooks=8, sufficiency_tolerance=1e-9)
    _expect(cca.n_subsets_evaluated == 256, "Must evaluate all 2^8 = 256 subsets")
    _expect(cca.shapley_efficiency_residual < 1e-12, "Exact Shapley values must sum to v(Full) - v(Empty)")
    _expect(cca.minimal_sufficient_subset == (0, 1, 2, 3), f"Expected minimal subset (0,1,2,3), got {cca.minimal_sufficient_subset}")
    _expect(all(abs(cca.shapley_values[i]) < 1e-12 for i in (4, 5, 6, 7)), "Dead codebooks must have 0 Shapley value")
    _expect(abs(cca.pairwise_interactions[0][1] - 0.10) < 1e-12, "Grabisch interaction I_01 must equal 0.10")

    # SYN-19: TISA where PQ quantization preserves coarse target (90%) but drops fine target (25%)
    tisa = en.token_information_survival_atlas(
        {"coarse": 1.0, "fine": 1.0},
        {
            "raw": {"coarse": 0.20, "fine": 0.20},
            "continuous": {"coarse": 0.22, "fine": 0.24},
            "pq_tokens": {"coarse": 0.28, "fine": 0.80},
        },
        ordered_stages=("raw", "continuous", "pq_tokens"),
    )
    _expect(np.isclose(float(tisa.survival_ratios["coarse"]["pq_tokens"]), 0.90), "Expected 0.90 coarse survival")
    _expect(np.isclose(float(tisa.survival_ratios["fine"]["pq_tokens"]), 0.25), "Expected 0.25 fine survival")
    _expect(tisa.bottleneck_stage_per_task["fine"] == "continuous->pq_tokens", "Fine bottleneck must be continuous->pq_tokens")

    # EN-ALG-76: CSOF Pareto frontier
    V = np.array([[0.1, 0.2, 96.0, 10.0, 0.02], [0.2, 0.1, 48.0, 5.0, 0.03], [0.3, 0.3, 96.0, 12.0, 0.05]])
    front = en.cross_scale_observability_frontier(V, config_names=("A", "B", "C_dominated"))
    _expect(front.pareto_optimal_configs == ("A", "B") and front.dominated_indices == (2,), f"Unexpected frontier: {front}")
