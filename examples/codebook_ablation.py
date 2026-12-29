"""Example 4: EN-ALG-56 Codebook Effective Capacity & EN-ALG-75 256-Subset Shapley Ablation."""

from __future__ import annotations

import json
import numpy as np
import enter_neuro as en


def run_example() -> dict[str, object]:
    adapter = en.BraintokenAdapter.load("human", force_reference=True)
    rng = np.random.default_rng(20261229)
    t_axis = np.linspace(0.0, 2.0, 256, dtype=float)
    eeg = 25e-6 * np.sin(2.0 * np.pi * 10.0 * t_axis)[None, :] * np.ones((16, 1)) + rng.normal(
        0.0, 2e-6, size=(16, 256)
    )
    toks = adapter.encode(adapter.prepare("human/eeg", eeg, fs=128.0))
    cap = en.codebook_effective_capacity(toks.ids)

    base_w = (0.28, 0.22, 0.16, 0.12, 0.08, 0.04, 0.00, 0.00)
    cca = en.counterfactual_codebook_ablation(
        lambda sub: sum(base_w[i] for i in sub) + (0.06 if (0 in sub and 1 in sub) else 0.0),
        n_codebooks=8,
        sufficiency_tolerance=0.05,
    )
    return {"capacity": cap, "shapley_ablation_256": cca.to_dict()}


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2))
