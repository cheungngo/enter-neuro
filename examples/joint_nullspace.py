"""Example 2: EN-ALG-26 Joint Nullspace Defect & EN-ALG-32 Nonlinear Identifiability Gap."""

from __future__ import annotations

import json
import numpy as np
import enter_neuro as en


def run_example() -> dict[str, object]:
    A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    vis = en.joint_nullspace_defect(A, np.array([[1.0, 2.0, 0.0]]))
    hid = en.joint_nullspace_defect(A, np.array([[0.0, 0.0, 1.0]]))

    states = np.array([[-1.5], [-1.0], [-0.5], [0.5], [1.0], [1.5]], dtype=float)
    nonlin = en.nonlinear_identifiability_gap(
        states,
        obs_fn=lambda x: x * x,
        target_fn=lambda x: x,
        collision_epsilon=1e-6,
    )
    return {
        "visible_linear_target": vis.to_dict(),
        "nullspace_invisible_target": hid.to_dict(),
        "nonlinear_folding_gap": nonlin.to_dict(),
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2))
