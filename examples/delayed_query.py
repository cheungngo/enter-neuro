"""Example 3: EN-ALG-33 Accessible Memory Inventory, EN-ALG-34 Delayed Query, and EN-ALG-35 Freshness."""

from __future__ import annotations

import json
import numpy as np
import enter_neuro as en


def run_example() -> dict[str, object]:
    contract = en.ObservationContract(
        contract_id="OBS-CAUSAL-DELAYED-QUERY",
        permitted_inputs=("braintoken_ids",),
        target_outputs=("queried_bit",),
        memory_policy="RESET_PER_UNIT",
        permitted_controls=("post_delay_query",),
        max_lookahead_steps=0,
        allows_subject_identity=False,
        allows_session_metadata=False,
    )
    mem = en.complete_accessible_memory_audit(
        contract,
        actual_inputs=("braintoken_ids", "post_delay_query"),
        actual_lookahead_steps=0,
        hidden_state_reset_between_units=True,
        token_only_score=0.75,
        complete_state_score=0.76,
        metadata_only_score=0.50,
    )
    dq = en.delayed_query_benchmark(n_trials=4000, rng_seed=20261229)
    rng = np.random.default_rng(20261229)
    fresh = en.query_freshness_audit(rng.normal(size=(80, 4)), rng.integers(0, 2, size=80))
    return {
        "accessible_memory": mem.to_dict(),
        "delayed_query_benchmark": dq.to_dict(),
        "query_freshness": fresh.to_dict(),
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2))
