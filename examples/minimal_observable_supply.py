"""Example 1: EN-ALG-25 Minimal Observable Supply & EN-ALG-73 Fibre Resolution Engine."""

from __future__ import annotations

import json
import numpy as np
import enter_neuro as en


def run_example() -> dict[str, object]:
    base_obs = np.array([[0.0], [0.02], [1.0], [1.01]], dtype=float)
    targets = np.array([0.0, 2.0, 0.0, 2.0], dtype=float)
    cand_gamma = np.array([[0.0], [1.8], [0.0], [0.02]], dtype=float)
    cand_pupil = np.array([[0.0], [0.03], [0.0], [1.9]], dtype=float)
    cand_emg = np.array([[0.0], [1.6], [0.0], [1.7]], dtype=float)

    mos = en.minimal_observable_supply(
        base_obs,
        targets,
        [cand_gamma, cand_pupil, cand_emg],
        costs=np.array([1.0, 1.0, 1.6]),
        observable_names=("gamma_band", "pupil_diameter", "emg_envelope"),
    )

    sep_s15 = np.array([[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [0, 1, 0, 1]])
    nfre = en.neural_fibre_resolution_engine(sep_s15, np.array([1.0, 1.0, 2.0, 1.0]), budget=3.0)
    return {"minimal_observable_supply": mos.to_envelope(), "nfre_worked_example": nfre.to_dict()}


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2))
