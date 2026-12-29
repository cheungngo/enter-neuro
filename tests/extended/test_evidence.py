"""Tests for EN-ALG-79 (CGNA), EN-ALG-80 (Evidence Compiler), Flagship ENTER-NFRE-X, and 80-algorithm registries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import enter_neuro as en

REPO_ROOT = Path(__file__).resolve().parents[2]


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_syn20_counterexample_guided_neural_audit_epistemic_separation() -> None:
    samples = [np.array([1.0, 2.0, -1.0]), np.array([-0.5, 3.0, 2.0])]

    # 1. Empirical survival on non-exhaustive domain MUST return NO_COUNTEREXAMPLE_FOUND (never CERTIFIED_BOUND)
    surv = en.counterexample_guided_neural_audit(
        samples,
        lambda x: x / max(float(np.linalg.norm(x)), 1e-12),
        [("pos_scale", lambda x: 2.5 * x)],
        epsilon=1e-9,
        exhaustive_finite_domain=False,
    )
    _expect(surv.verdict == "NO_COUNTEREXAMPLE_FOUND", f"Expected NO_COUNTEREXAMPLE_FOUND, got {surv.verdict}")

    # 2. Falsified invariance returns COUNTEREXAMPLE_FOUND with witness
    fals = en.counterexample_guided_neural_audit(
        samples,
        lambda x: x,
        [("shift", lambda x: x + 1.0)],
        epsilon=0.1,
    )
    _expect(fals.verdict == "COUNTEREXAMPLE_FOUND" and fals.witness_sample_index == 0, f"Expected witness 0: {fals}")

    # 3. Exhaustive finite domain returns EXHAUSTIVE_FINITE_PASS
    exh = en.counterexample_guided_neural_audit(
        samples,
        lambda x: np.sort(x),
        [("reverse", lambda x: x[::-1])],
        epsilon=1e-12,
        exhaustive_finite_domain=True,
    )
    _expect(exh.verdict == "EXHAUSTIVE_FINITE_PASS", f"Expected EXHAUSTIVE_FINITE_PASS, got {exh.verdict}")


def test_en_alg_80_non_compensatory_mandatory_gates_and_nfre_x_and_registries() -> None:
    # Failing a single mandatory gate (e.g., group_independence=False) blocks positive conclusion even if all 6 dimensions pass!
    blocked = en.enter_neural_evidence_compiler(
        identifiability=en.EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        robustness=en.EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        generalization=en.EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        calibration=en.EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        uncertainty_quality=en.EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        provenance_completeness=en.EvidenceDimensionStatus.CERTIFIED_UNDER_ASSUMPTIONS,
        gate_statuses={
            "observation_contract": True,
            "group_independence": False,
            "target_definition": True,
            "calibration_integrity": True,
            "uncertainty_reporting": True,
            "source_provenance": True,
        },
    )
    _expect(not blocked.unrestricted_positive_conclusion_permitted, "Failed mandatory gate must block unrestricted conclusion")
    _expect(blocked.failed_mandatory_gates == ("group_independence",), f"Expected group_independence failure: {blocked}")
    _expect(blocked.overall_compiler_status == "BLOCKED_BY_MANDATORY_GATE_OR_DIMENSION_FAILURE", "Expected blocked compiler status")

    passed = en.enter_neural_evidence_compiler(
        identifiability=en.EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        robustness=en.EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        generalization=en.EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        calibration=en.EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        uncertainty_quality=en.EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        provenance_completeness=en.EvidenceDimensionStatus.CERTIFIED_UNDER_ASSUMPTIONS,
        gate_statuses={g: True for g in en.MANDATORY_GATES},
    )
    _expect(passed.unrestricted_positive_conclusion_permitted, "All passed gates & dimensions should permit scoped conclusion")
    _expect(passed.to_dict()["BAR_INCREMENT"] == 0, "BAR_INCREMENT must remain 0")

    # Flagship ENTER-NFRE-X pipeline
    nfre_x = en.enter_nfre_x_pipeline()
    _expect(nfre_x["pipeline"] == "ENTER-NFRE-X" and nfre_x["nfre_selection"]["selected"] == [1, 0, 3], f"Unexpected NFRE-X: {nfre_x}")

    # Verify all 80 algorithms (EN-ALG-01..80) exist, are callable on `enter_neuro`, and JSON registries parse cleanly
    _expect(len(en.EXTENDED_ALGORITHM_REGISTRY) == 56, "Expected 56 extended algorithms")
    _expect(len(en.COMBINED_80_ALGORITHM_REGISTRY) == 80, "Expected 80 combined algorithms")
    _expect(len(en.EXTENDED_CONJECTURE_REGISTER_15) == 15, "Expected 15 scoped conjectures")
    expected_ids = [f"EN-ALG-{i:02d}" for i in range(1, 81)]
    actual_ids = [entry["algorithm_id"] for entry in en.COMBINED_80_ALGORITHM_REGISTRY]
    _expect(actual_ids == expected_ids, "Combined registry must enumerate EN-ALG-01..EN-ALG-80 in exact order")
    for entry in en.COMBINED_80_ALGORITHM_REGISTRY:
        fn_name = str(entry["function"])
        _expect(callable(getattr(en, fn_name, None)), f"Function {fn_name} for {entry['algorithm_id']} not exported on enter_neuro")
        _expect(entry["BAR_INCREMENT"] == 0 and entry["is_premise"] is False, "Governance locks violated in registry")

    for rel_json in (
        "registries/extended_algorithms.json",
        "registries/manuscript_sources.json",
        "registries/observation_contracts.json",
        "registries/evidence_statuses.json",
        "schemas/extended_algorithm.schema.json",
        "schemas/observation_contract.schema.json",
        "schemas/fibre_resolution.schema.json",
        "schemas/evidence_artifact.schema.json",
    ):
        parsed = json.loads((REPO_ROOT / rel_json).read_text(encoding="utf-8"))
        _expect(isinstance(parsed, dict), f"Failed to parse JSON file {rel_json}")
