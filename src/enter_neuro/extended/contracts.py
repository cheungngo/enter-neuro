"""Core transfer policies, provenance classes, observation contracts, and result envelopes (v0.3.0)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from enter_neuro._compat import _to_jsonable
from enter_neuro._version import BAR_INCREMENT, __version__

TRANSFER_POLICY: Mapping[str, Any] = MappingProxyType(
    {
        "transfer_status": "ANALOGY_DECLARED",
        "is_premise": False,
        "BAR_INCREMENT": BAR_INCREMENT,
        "host_c_created": False,
        "cortical_register_bar": "0/3",
        "time_machine_bar": "0/3",
    }
)

SCIENTIFIC_POLICY: Mapping[str, bool] = MappingProxyType(
    {
        "biological_mechanism_identified": False,
        "causal_identification_established": False,
        "quantum_process_identified": False,
        "clinical_validity_established": False,
        "independent_replication": False,
        "mathematical_novelty_verified": False,
    }
)

MANDATORY_GATES: tuple[str, ...] = (
    "observation_contract",
    "group_independence",
    "target_definition",
    "calibration_integrity",
    "uncertainty_reporting",
    "source_provenance",
)


class ProvenanceClass(str, Enum):
    DOCUMENTARY_TRANSFER = "DOCUMENTARY_TRANSFER"
    COMPOSITE_TRANSFER = "COMPOSITE_TRANSFER"
    STANDARD_EXTENSION = "STANDARD_EXTENSION"
    ORIGINAL_PROPOSAL = "ORIGINAL_PROPOSAL"


class EvidenceLevel(str, Enum):
    LEVEL_0_DOCUMENTARY_ANALOGY = "LEVEL_0_DOCUMENTARY_ANALOGY"
    LEVEL_1_MATHEMATICAL_SPECIFICATION = "LEVEL_1_MATHEMATICAL_SPECIFICATION"
    LEVEL_2_EXECUTABLE_IMPLEMENTATION = "LEVEL_2_EXECUTABLE_IMPLEMENTATION"
    LEVEL_3_SYNTHETIC_PROPERTY_VERIFICATION = "LEVEL_3_SYNTHETIC_PROPERTY_VERIFICATION"
    LEVEL_4_REAL_DATA_EVALUATION = "LEVEL_4_REAL_DATA_EVALUATION"
    LEVEL_5_INDEPENDENT_COHORT_REPLICATION = "LEVEL_5_INDEPENDENT_COHORT_REPLICATION"
    LEVEL_6_INDEPENDENTLY_REPRODUCED_RESULT = "LEVEL_6_INDEPENDENTLY_REPRODUCED_RESULT"


class EvidenceDimensionStatus(str, Enum):
    NOT_EVALUATED = "NOT_EVALUATED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    FAILED = "FAILED"
    PARTIAL = "PARTIAL"
    PASSED_DECLARED_TEST = "PASSED_DECLARED_TEST"
    CERTIFIED_UNDER_ASSUMPTIONS = "CERTIFIED_UNDER_ASSUMPTIONS"


@dataclass(frozen=True)
class ObservationContract:
    """Explicit declaration of permitted decoder inputs, memory state, controls, and timing."""

    contract_id: str
    permitted_inputs: tuple[str, ...]
    target_outputs: tuple[str, ...]
    memory_policy: str
    permitted_controls: tuple[str, ...]
    max_lookahead_steps: int = 0
    allows_subject_identity: bool = False
    allows_session_metadata: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "permitted_inputs": list(self.permitted_inputs),
            "target_outputs": list(self.target_outputs),
            "memory_policy": self.memory_policy,
            "permitted_controls": list(self.permitted_controls),
            "max_lookahead_steps": self.max_lookahead_steps,
            "allows_subject_identity": self.allows_subject_identity,
            "allows_session_metadata": self.allows_session_metadata,
        }


def build_extended_result_envelope(
    *,
    algorithm_id: str,
    results: Mapping[str, Any],
    parameters: Mapping[str, Any] | None = None,
    uncertainty: Mapping[str, Any] | None = None,
    assumptions: Sequence[str] = (),
    limitations: Sequence[str] = (),
    counterexamples: Sequence[Any] = (),
    provenance_class: ProvenanceClass = ProvenanceClass.DOCUMENTARY_TRANSFER,
    documentary_sources: Sequence[str] = (),
    dataset: str | None = None,
    model: str | None = None,
    observation_contract: ObservationContract | Mapping[str, Any] | None = None,
    identifiability_status: EvidenceDimensionStatus = EvidenceDimensionStatus.NOT_EVALUATED,
    robustness_status: EvidenceDimensionStatus = EvidenceDimensionStatus.NOT_EVALUATED,
    generalization_status: EvidenceDimensionStatus = EvidenceDimensionStatus.NOT_EVALUATED,
    calibration_status: EvidenceDimensionStatus = EvidenceDimensionStatus.NOT_EVALUATED,
) -> dict[str, Any]:
    """Construct the standardized Section 17.2 `ENTER_NEURO_ALGORITHM_RESULT` JSON artifact."""
    if isinstance(observation_contract, ObservationContract):
        oc_out: Any = observation_contract.to_dict()
    elif isinstance(observation_contract, Mapping):
        oc_out = _to_jsonable(dict(observation_contract))
    else:
        oc_out = None

    envelope = {
        "artifact_type": "ENTER_NEURO_ALGORITHM_RESULT",
        "schema_version": __version__,
        "algorithm_id": algorithm_id,
        "execution_status": "EXECUTED_SYNTHETIC_OR_DECLARED_INPUT",
        "evidence_level": EvidenceLevel.LEVEL_3_SYNTHETIC_PROPERTY_VERIFICATION.value,
        "dataset": dataset,
        "model": model,
        "observation_contract": oc_out,
        "parameters": _to_jsonable(dict(parameters)) if parameters is not None else {},
        "results": _to_jsonable(dict(results)),
        "uncertainty": _to_jsonable(dict(uncertainty)) if uncertainty is not None else {},
        "assumptions": list(assumptions),
        "limitations": list(limitations),
        "counterexamples": [_to_jsonable(c) for c in counterexamples],
        "provenance": {
            "provenance_class": provenance_class.value,
            "documentary_sources": list(documentary_sources),
            "package": f"enter-neuro/{__version__}",
        },
        "evidence": {
            "identifiability": identifiability_status.value,
            "robustness": robustness_status.value,
            "generalization": generalization_status.value,
            "calibration": calibration_status.value,
        },
        **dict(TRANSFER_POLICY),
        "bar_increment": BAR_INCREMENT,
        "scientific_policy": dict(SCIENTIFIC_POLICY),
    }
    # Validate strict RFC 8259 JSON serializability (no NaN / Infinity)
    _ = json.dumps(envelope, allow_nan=False)
    return envelope
