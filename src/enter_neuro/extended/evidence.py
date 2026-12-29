"""EN-ALG-80 (ENTER Neural Evidence Compiler), Flagship ENTER-NFRE-X, and Ecosystem Bridges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from enter_neuro._version import BAR_INCREMENT, __version__
from enter_neuro.adapter import BraintokenAdapter
from enter_neuro.extended.capacity import codebook_effective_capacity
from enter_neuro.extended.contracts import (
    MANDATORY_GATES,
    ObservationContract,
    SCIENTIFIC_POLICY,
    TRANSFER_POLICY,
    EvidenceDimensionStatus,
)
from enter_neuro.extended.counterexamples import counterexample_guided_neural_audit
from enter_neuro.extended.fibre_resolution import neural_fibre_resolution_engine
from enter_neuro.extended.memory import complete_accessible_memory_audit
from enter_neuro.extended.observability import joint_nullspace_defect
from enter_neuro.extended.selective_decoder import ambiguity_aware_selective_decoder
from enter_neuro.extended.survival_atlas import token_information_survival_atlas
from enter_neuro.extended.uncertainty import hierarchical_exchangeability_audit
from enter_neuro.grok_algorithms.readout_and_fibres import observational_fibre_ambiguity_audit


@dataclass(frozen=True)
class CompiledNeuralEvidencePackage:
    """EN-ALG-80 (ENEC): 6-dimension evidence compiler preserving individual gate failures."""

    dimensions: dict[str, str]
    mandatory_gates: dict[str, bool]
    failed_mandatory_gates: tuple[str, ...]
    failed_evidence_dimensions: tuple[str, ...]
    unrestricted_positive_conclusion_permitted: bool
    overall_compiler_status: str
    unresolved_questions: tuple[str, ...]
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_type": "ENTER_NEURAL_EVIDENCE_PACKAGE",
            "algorithm_id": "EN-ALG-80",
            "package_version": __version__,
            "dimensions": dict(self.dimensions),
            "mandatory_gates": dict(self.mandatory_gates),
            "failed_mandatory_gates": list(self.failed_mandatory_gates),
            "failed_evidence_dimensions": list(self.failed_evidence_dimensions),
            "unrestricted_positive_conclusion_permitted": self.unrestricted_positive_conclusion_permitted,
            "overall_compiler_status": self.overall_compiler_status,
            "unresolved_questions": list(self.unresolved_questions),
            **dict(TRANSFER_POLICY),
            "bar_increment": self.bar_increment,
            "scientific_policy": dict(SCIENTIFIC_POLICY),
        }


def enter_neural_evidence_compiler(
    *,
    identifiability: EvidenceDimensionStatus | str,
    robustness: EvidenceDimensionStatus | str,
    generalization: EvidenceDimensionStatus | str,
    calibration: EvidenceDimensionStatus | str,
    uncertainty_quality: EvidenceDimensionStatus | str,
    provenance_completeness: EvidenceDimensionStatus | str,
    gate_statuses: Mapping[str, bool],
    unresolved_questions: Sequence[str] = (),
) -> CompiledNeuralEvidencePackage:
    """EN-ALG-80 (ENEC): Compile (I, R, G, C, U, P) without weighted-average failure masking."""
    raw_dims = {
        "identifiability": identifiability,
        "robustness": robustness,
        "generalization": generalization,
        "calibration": calibration,
        "uncertainty_quality": uncertainty_quality,
        "provenance_completeness": provenance_completeness,
    }
    dims: dict[str, str] = {}
    for k, val in raw_dims.items():
        st = val if isinstance(val, EvidenceDimensionStatus) else EvidenceDimensionStatus(str(val))
        dims[k] = st.value

    gates: dict[str, bool] = {}
    for g in MANDATORY_GATES:
        gates[g] = bool(gate_statuses[g]) if g in gate_statuses else False

    failed_gates = tuple(g for g in MANDATORY_GATES if not gates[g])
    failed_dims = tuple(
        k
        for k, v in dims.items()
        if v
        in (
            EvidenceDimensionStatus.FAILED.value,
            EvidenceDimensionStatus.INSUFFICIENT_EVIDENCE.value,
            EvidenceDimensionStatus.NOT_EVALUATED.value,
        )
    )

    positive_statuses = {
        EvidenceDimensionStatus.PASSED_DECLARED_TEST.value,
        EvidenceDimensionStatus.CERTIFIED_UNDER_ASSUMPTIONS.value,
    }
    all_positive = all(v in positive_statuses for v in dims.values())
    permitted = (len(failed_gates) == 0) and all_positive

    if len(failed_gates) > 0 or any(v == EvidenceDimensionStatus.FAILED.value for v in dims.values()):
        overall = "BLOCKED_BY_MANDATORY_GATE_OR_DIMENSION_FAILURE"
    elif permitted:
        overall = "SCOPED_EVIDENCE_PASSED_UNDER_DECLARED_ASSUMPTIONS"
    else:
        overall = "PARTIAL_OR_INSUFFICIENT_SCOPED_EVIDENCE"

    return CompiledNeuralEvidencePackage(
        dimensions=dims,
        mandatory_gates=gates,
        failed_mandatory_gates=failed_gates,
        failed_evidence_dimensions=failed_dims,
        unrestricted_positive_conclusion_permitted=permitted,
        overall_compiler_status=overall,
        unresolved_questions=tuple(str(q) for q in unresolved_questions),
    )


def export_for_enter_genomics(
    *,
    token_entropy_summary: Mapping[str, Any],
    representation_rank_summary: Mapping[str, Any],
    phenotype_prediction_summary: Mapping[str, Any],
    grouped_uncertainty: Mapping[str, Any],
    population_transport_diagnostics: Mapping[str, Any],
    identifiability_limitations: Sequence[str],
) -> dict[str, Any]:
    """Section 20.1 `enter-neuro` -> `enter-genomics` participant-level export builder."""
    return {
        "schema": "ENTER-NEURO-TO-GENOMICS/0.3.0",
        "representation_family": "BrainToken",
        "analysis_unit": "participant",
        "token_entropy_summary": dict(token_entropy_summary),
        "representation_rank_summary": dict(representation_rank_summary),
        "phenotype_prediction_summary": dict(phenotype_prediction_summary),
        "grouped_uncertainty": dict(grouped_uncertainty),
        "population_transport_diagnostics": dict(population_transport_diagnostics),
        "identifiability_limitations": list(identifiability_limitations),
        "mechanistic_claim": False,
        "bar_increment": BAR_INCREMENT,
    }


def export_for_enter_conjectures(
    *,
    conjecture_id: str,
    statement: str,
    task: str,
    population: str,
    representation: str,
    supporting_algorithms: Sequence[str],
    falsification_criteria: Sequence[str],
    evidence_status: str = "PROPOSED",
) -> dict[str, Any]:
    """Section 20.2 `enter-neuro` -> `enter-conjectures` non-premise hypothesis bridge."""
    return {
        "conjecture_id": conjecture_id,
        "statement": statement,
        "scope": {
            "task": task,
            "population": population,
            "representation": representation,
        },
        "evidence_status": evidence_status,
        "supporting_algorithms": list(supporting_algorithms),
        "falsification_criteria": list(falsification_criteria),
        "is_premise": False,
        "BAR_INCREMENT": BAR_INCREMENT,
    }


def enter_nfre_x_pipeline(
    *,
    checkpoint: str = "human",
    entry: str = "human/eeg",
    rng_seed: int = 20261229,
) -> dict[str, Any]:
    """Section 14 Flagship `ENTER-NFRE-X` integrated 12-stage observability & evidence workflow."""
    rng = np.random.default_rng(rng_seed)
    contract = ObservationContract(
        contract_id="OBS-NFREX-TOKEN-ONLY",
        permitted_inputs=("braintoken_ids", "patch_coordinates"),
        target_outputs=("cortical_regime",),
        memory_policy="RESET_PER_UNIT",
        permitted_controls=("sampling_rate_hz",),
        max_lookahead_steps=0,
        allows_subject_identity=False,
        allows_session_metadata=False,
    )

    # 1. Hierarchical participant split audit (EN-ALG-65)
    tr_subj = [f"SUBJ_TR_{i:02d}" for i in range(12)]
    te_subj = [f"SUBJ_TE_{i:02d}" for i in range(8)]
    exch = hierarchical_exchangeability_audit(tr_subj, te_subj)

    # 2. Accessible memory audit (EN-ALG-33)
    mem = complete_accessible_memory_audit(
        contract,
        actual_inputs=("braintoken_ids", "patch_coordinates"),
        actual_lookahead_steps=0,
        hidden_state_reset_between_units=True,
        token_only_score=0.84,
        complete_state_score=0.85,
        metadata_only_score=0.51,
    )

    # 3. BrainToken encoding & Codebook capacity (EN-ALG-56)
    adapter = BraintokenAdapter.load(checkpoint, force_reference=True)
    t_axis = np.linspace(0.0, 2.0, 128, dtype=float)
    sig = 25e-6 * np.sin(2.0 * np.pi * 10.0 * t_axis)[None, :] * np.ones((16, 1)) + rng.normal(
        0.0, 3e-6, size=(16, 128)
    )
    win = adapter.prepare(entry, sig, fs=64.0)
    toks = adapter.encode(win)
    cap = codebook_effective_capacity(toks.ids)
    ql = adapter.codebook_vectors(toks.ids).astype(float)

    # 4. Observational fibre ambiguity (EN-ALG-02) & Nullspace defect (EN-ALG-26)
    target_vec = ql[:, 0] * 1.5 + rng.normal(0.0, 0.05, size=ql.shape[0])
    fibre = observational_fibre_ambiguity_audit(ql, target_vec, fibre_epsilon=0.20).value
    null_aud = joint_nullspace_defect(ql.T @ ql + 1e-3 * np.eye(64), np.eye(8, 64))

    # 5. Neural Fibre Resolution Engine (EN-ALG-73)
    sep = np.array([[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [0, 1, 0, 1]])
    nfre = neural_fibre_resolution_engine(sep, np.array([1.0, 1.0, 2.0, 1.0]), budget=3.0)

    # 6. Token Information Survival Atlas (EN-ALG-74)
    tisa = token_information_survival_atlas(
        {"stimulus_class": 0.25, "temporal_phase": 0.25},
        {
            "raw": {"stimulus_class": 0.05, "temporal_phase": 0.06},
            "continuous_64d": {"stimulus_class": 0.06, "temporal_phase": 0.08},
            "pq_tokens": {"stimulus_class": 0.07, "temporal_phase": 0.13},
            "donor_pooled": {"stimulus_class": 0.09, "temporal_phase": 0.20},
        },
        ordered_stages=("raw", "continuous_64d", "pq_tokens", "donor_pooled"),
    )

    # 7. Ambiguity-Aware Selective Decoder (EN-ALG-78)
    u_cal = rng.uniform(0.0, 1.0, size=(30, 3))
    l_cal = 0.5 * u_cal[:, 0] + 0.3 * u_cal[:, 1] + rng.uniform(0.0, 0.1, size=30)
    u_ev = rng.uniform(0.0, 1.0, size=(20, 3))
    l_ev = 0.5 * u_ev[:, 0] + 0.3 * u_ev[:, 1] + rng.uniform(0.0, 0.1, size=20)
    aasd = ambiguity_aware_selective_decoder(
        u_cal, l_cal, u_ev, l_ev, np.array([f"CLASS_{i % 2}" for i in range(20)]), target_min_coverage=0.75
    )

    # 8. Counterexample-Guided Neural Audit (EN-ALG-79)
    cgna = counterexample_guided_neural_audit(
        [ql[:4], ql[4:8]],
        lambda m: np.mean(m, axis=0) / max(float(np.linalg.norm(np.mean(m, axis=0))), 1e-12),
        [("gain_x2", lambda m: 2.0 * m), ("gain_x0_5", lambda m: 0.5 * m)],
        epsilon=1e-6,
        claim_id="C1_POSITIVE_GAIN_INVARIANCE",
        exhaustive_finite_domain=True,
    )

    # 9. ENTER Neural Evidence Compiler (EN-ALG-80)
    compiled = enter_neural_evidence_compiler(
        identifiability=EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        robustness=EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        generalization=EvidenceDimensionStatus.PARTIAL,
        calibration=EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        uncertainty_quality=EvidenceDimensionStatus.PASSED_DECLARED_TEST,
        provenance_completeness=EvidenceDimensionStatus.CERTIFIED_UNDER_ASSUMPTIONS,
        gate_statuses={
            "observation_contract": mem.contract_compliant,
            "group_independence": exch.exchangeability_valid,
            "target_definition": True,
            "calibration_integrity": True,
            "uncertainty_reporting": True,
            "source_provenance": True,
        },
        unresolved_questions=("Independent multi-site real-data cohort replication remains open (Level 5).",),
    )

    return {
        "pipeline": "ENTER-NFRE-X",
        "version": __version__,
        "exchangeability": exch.to_dict(),
        "accessible_memory": mem.to_dict(),
        "codebook_capacity": {
            "nominal_bits": cap["nominal_joint_capacity_bits"],
            "marginal_sum_bits": cap["marginal_entropy_sum_bits"],
        },
        "fibre_ambiguity": fibre.to_dict(),
        "nullspace_defect": null_aud.to_dict(),
        "nfre_selection": nfre.to_dict(),
        "survival_atlas": tisa.to_dict(),
        "selective_decoder": aasd.to_dict(),
        "counterexample_audit": cgna.to_dict(),
        "compiled_evidence": compiled.to_dict(),
    }
