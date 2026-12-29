"""Example 5: EN-ALG-74 Token Information Survival Atlas & EN-ALG-76 Cross-Scale Frontier."""

from __future__ import annotations

import json
import numpy as np
import enter_neuro as en


def run_example() -> dict[str, object]:
    atlas = en.token_information_survival_atlas(
        {"coarse_sleep_stage": 0.32, "fine_gamma_phase": 0.32},
        {
            "raw_signal": {"coarse_sleep_stage": 0.05, "fine_gamma_phase": 0.04},
            "continuous_64d": {"coarse_sleep_stage": 0.06, "fine_gamma_phase": 0.06},
            "pq_8x4096_tokens": {"coarse_sleep_stage": 0.07, "fine_gamma_phase": 0.15},
            "donor_pseudobulk": {"coarse_sleep_stage": 0.09, "fine_gamma_phase": 0.29},
        },
        ordered_stages=("raw_signal", "continuous_64d", "pq_8x4096_tokens", "donor_pseudobulk"),
    )
    obj = np.array(
        [
            [0.08, 0.10, 96.0, 12.0, 0.04],
            [0.11, 0.14, 48.0, 6.0, 0.03],
            [0.19, 0.25, 64.0, 9.0, 0.09],
        ],
        dtype=float,
    )
    frontier = en.cross_scale_observability_frontier(
        obj, config_names=("full_8cb_fine", "compact_4cb_medium", "dominated_baseline")
    )
    return {"survival_atlas": atlas.to_dict(), "observability_frontier": frontier.to_dict()}


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2))
