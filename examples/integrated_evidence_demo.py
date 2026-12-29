"""Example 6: Flagship ENTER-NFRE-X Workflow, EN-ALG-80 Evidence Compiler, and Ecosystem Exports."""

from __future__ import annotations

import json
import enter_neuro as en


def run_example() -> dict[str, object]:
    nfre_x = en.enter_nfre_x_pipeline()
    genomics_export = en.export_for_enter_genomics(
        token_entropy_summary=nfre_x["codebook_capacity"],
        representation_rank_summary={"nullspace_rank": nfre_x["nullspace_defect"]["observation_rank"]},
        phenotype_prediction_summary={"selective_risk": nfre_x["selective_decoder"]["heldout_selective_risk"]},
        grouped_uncertainty={"independent_unit": "participant"},
        population_transport_diagnostics={"status": "SINGLE_COHORT_SYNTHETIC"},
        identifiability_limitations=["Finite-sample tokenization does not identify cellular mechanism."],
    )
    conj_export = en.export_for_enter_conjectures(
        conjecture_id="EN-CONJ-004",
        statement="Quantization preserves coarse regime targets better than fine temporal phase targets.",
        task="multi_target_survival_comparison",
        population="synthetic_human_eeg",
        representation="BrainToken_8x4096",
        supporting_algorithms=("EN-ALG-56", "EN-ALG-74", "EN-ALG-80"),
        falsification_criteria=("Survival ratio S_pq_fine >= S_pq_coarse on held-out donor split.",),
    )
    return {
        "enter_nfre_x": nfre_x,
        "enter_genomics_export": genomics_export,
        "enter_conjectures_export": conj_export,
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2))
