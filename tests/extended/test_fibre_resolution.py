"""Tests for EN-ALG-73 Neural Fibre Resolution Engine (Section 15.2 & 15.3 worked specification)."""

from __future__ import annotations

import numpy as np
import pytest
import enter_neuro as en


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_section_15_3_worked_nfre_example_and_properties() -> None:
    separation = np.array(
        [
            [1, 0, 1, 0],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            [0, 1, 0, 1],
        ],
        dtype=int,
    )
    costs = np.array([1.0, 1.0, 2.0, 1.0], dtype=float)
    res = en.neural_fibre_resolution_engine(separation, costs, budget=3.0)

    _expect(res.selected == (1, 0, 3), f"Expected deterministic greedy sequence (1, 0, 3), got {res.selected}")
    _expect(abs(res.total_cost - 3.0) < 1e-12, "Expected total cost 3.0")
    _expect(res.fully_resolved == 5 and res.unresolved == 0, "Expected all 5 pairs resolved")
    _expect(abs(res.weighted_resolution - 1.0) < 1e-12, "Expected weighted_resolution == 1.0")
    _expect(not res.optimality_certified, "Greedy solver must set optimality_certified=False")
    _expect(not res.population_identifiability_certified, "Must keep population_identifiability_certified=False")

    # Budget monotonicity across B in {0, 1, 2, 3}
    res_b0 = en.neural_fibre_resolution_engine(separation, costs, budget=0.0)
    res_b1 = en.neural_fibre_resolution_engine(separation, costs, budget=1.0)
    res_b2 = en.neural_fibre_resolution_engine(separation, costs, budget=2.0)
    _expect(
        res_b0.weighted_resolution <= res_b1.weighted_resolution <= res_b2.weighted_resolution <= res.weighted_resolution,
        "Expected monotone resolution across greedy prefix budgets",
    )


def test_nfre_failure_group_redundancy_and_validation() -> None:
    # Require r_u = 2 distinct failure groups; duplicate columns from same group must not double-count
    sep = np.array([[1, 1, 1], [1, 1, 1]], dtype=int)
    costs = np.array([1.0, 1.0, 1.2], dtype=float)
    req = np.array([2, 2], dtype=int)
    groups = ("elektro_amp_A", "elektro_amp_A", "optical_pupil_B")

    res = en.neural_fibre_resolution_engine(sep, costs, budget=2.5, required=req, failure_groups=groups)
    _expect(res.selected == (0, 2), f"Expected distinct failure groups (0, 2), got {res.selected}")
    _expect(res.fully_resolved == 2 and res.partially_resolved == 0, "Expected 2x distinct-group full coverage")

    with pytest.raises(ValueError):
        _ = en.neural_fibre_resolution_engine(np.array([[2, 0]]), np.array([1.0, 1.0]), budget=1.0)
