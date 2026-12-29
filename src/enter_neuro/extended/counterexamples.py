"""EN-ALG-79 (CGNA): Counterexample-Guided Neural Audit for invariance & claim falsification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from enter_neuro._version import BAR_INCREMENT

VALID_CGNA_VERDICTS = (
    "COUNTEREXAMPLE_FOUND",
    "NO_COUNTEREXAMPLE_FOUND",
    "EXHAUSTIVE_FINITE_PASS",
    "CERTIFIED_BOUND",
    "INVALID_TEST_DOMAIN",
    "INSUFFICIENT_EVIDENCE",
)


@dataclass(frozen=True)
class CounterexampleAuditResult:
    """EN-ALG-79 (CGNA): Falsification result never conflating NO_COUNTEREXAMPLE_FOUND with CERTIFIED_BOUND."""

    claim_id: str
    verdict: str
    max_violation: float | None
    epsilon_threshold: float
    tested_pairs: int
    witness_sample_index: int | None
    witness_transform_name: str | None
    exhaustive_domain: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-79",
            "claim_id": self.claim_id,
            "verdict": self.verdict,
            "max_violation": self.max_violation,
            "epsilon_threshold": self.epsilon_threshold,
            "tested_pairs": self.tested_pairs,
            "witness_sample_index": self.witness_sample_index,
            "witness_transform_name": self.witness_transform_name,
            "exhaustive_domain": self.exhaustive_domain,
            "bar_increment": self.bar_increment,
        }


def counterexample_guided_neural_audit(
    samples: Sequence[np.ndarray],
    representation_fn: Callable[[np.ndarray], np.ndarray],
    transforms: Sequence[tuple[str, Callable[[np.ndarray], np.ndarray]]],
    *,
    epsilon: float,
    claim_id: str = "C1_INVARIANCE",
    exhaustive_finite_domain: bool = False,
    analytical_certified_bound: float | None = None,
) -> CounterexampleAuditResult:
    """EN-ALG-79 (CGNA): Search sup_{x in X, g in G} ||f(x) - f(g(x))||_2 against epsilon."""
    if not math.isfinite(epsilon) or epsilon < 0.0:
        return CounterexampleAuditResult(
            claim_id, "INVALID_TEST_DOMAIN", None, float(epsilon), 0, None, None, False
        )
    if len(samples) == 0 or len(transforms) == 0:
        return CounterexampleAuditResult(
            claim_id, "INSUFFICIENT_EVIDENCE", None, float(epsilon), 0, None, None, False
        )

    max_v = -1.0
    wit_idx: int | None = None
    wit_name: str | None = None
    tested = 0

    for idx, x_raw in enumerate(samples):
        x = np.asarray(x_raw, dtype=float)
        if not np.isfinite(x).all():
            return CounterexampleAuditResult(
                claim_id, "INVALID_TEST_DOMAIN", None, float(epsilon), tested, idx, None, False
            )
        fx = np.asarray(representation_fn(x), dtype=float).reshape(-1)
        for t_name, g_fn in transforms:
            gx = np.asarray(g_fn(x), dtype=float)
            fgx = np.asarray(representation_fn(gx), dtype=float).reshape(-1)
            v = float(np.linalg.norm(fx - fgx))
            tested += 1
            if v > max_v:
                max_v = v
            if v > epsilon and wit_idx is None:
                wit_idx = idx
                wit_name = str(t_name)

    if max_v > epsilon:
        verdict = "COUNTEREXAMPLE_FOUND"
    elif analytical_certified_bound is not None and analytical_certified_bound <= epsilon:
        verdict = "CERTIFIED_BOUND"
    elif exhaustive_finite_domain:
        verdict = "EXHAUSTIVE_FINITE_PASS"
    else:
        # Never promote empirical finite-sample survival to CERTIFIED_BOUND!
        verdict = "NO_COUNTEREXAMPLE_FOUND"

    return CounterexampleAuditResult(
        claim_id=claim_id,
        verdict=verdict,
        max_violation=max_v,
        epsilon_threshold=float(epsilon),
        tested_pairs=tested,
        witness_sample_index=wit_idx,
        witness_transform_name=wit_name,
        exhaustive_domain=bool(exhaustive_finite_domain),
    )
