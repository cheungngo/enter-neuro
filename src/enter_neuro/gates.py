"""ENTER-SIS 4.4 mask-aware waveform reconstruction fidelity gates."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from enter_neuro._compat import (
    NeuroFlag,
    NeuroFlagCode,
    NeuroLifted,
    NeuroMissingReason,
    NeuroProvenance,
    NeuroResult,
    sha256_array,
)
from enter_neuro._version import BAR_INCREMENT
from enter_neuro.adapter import BackendMode, DecodedWindow, PreparedWindow


class GateVerdict(str, Enum):
    PASS = "PASS"
    QUARANTINED_BOT_MISS = "QUARANTINED_BOT_MISS"


@dataclass(frozen=True)
class ReconstructionGateReport:
    entry: str
    status: GateVerdict
    pearson_r: NeuroLifted[float]
    r2: NeuroLifted[float]
    nrmse: NeuroLifted[float]
    observed_samples: int
    observed_fraction: float
    min_r2_threshold: float
    min_pearson_r_threshold: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry": self.entry,
            "status": self.status.value,
            "pearson_r": self.pearson_r.to_serializable(),
            "r2": self.r2.to_serializable(),
            "nrmse": self.nrmse.to_serializable(),
            "observed_samples": self.observed_samples,
            "observed_fraction": self.observed_fraction,
            "min_r2_threshold": self.min_r2_threshold,
            "min_pearson_r_threshold": self.min_pearson_r_threshold,
            "bar_increment": self.bar_increment,
        }


def audit_reconstruction_fidelity(
    window: PreparedWindow,
    decoded: DecodedWindow,
    *,
    min_r2: float = 0.85,
    min_pearson_r: float = 0.90,
    min_observed_samples: int = 16,
    claim_id: str = "NEURO-GATE-RECON",
) -> NeuroResult[ReconstructionGateReport]:
    """Evaluate round-trip reconstruction strictly over `window.sample_mask == True`.

    Prevents BrainToken's zero-filled masked positions from inflating or deflating
    reconstruction R^2 and quarantines failed/degenerate windows as explicit bot_MISS.
    """
    if window.entry != decoded.entry:
        raise ValueError(f"Entry mismatch: {window.entry!r} vs {decoded.entry!r}.")
    if window.signal.shape != decoded.reconstructed.shape:
        raise ValueError(
            f"Shape mismatch: {window.signal.shape} vs {decoded.reconstructed.shape}."
        )

    joint_mask = np.logical_and(window.sample_mask, decoded.sample_mask)
    n_obs = int(np.count_nonzero(joint_mask))
    obs_frac = float(n_obs / joint_mask.size) if joint_mask.size > 0 else 0.0

    flags: list[NeuroFlag] = [
        NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Computational reconstruction audit only.")
    ]
    if decoded.backend_mode is BackendMode.DETERMINISTIC_PQ_REFERENCE:
        flags.append(
            NeuroFlag(
                NeuroFlagCode.REFERENCE_BACKEND_ONLY,
                "Evaluated on deterministic PQ reference backend, not HuggingFace Safetensors.",
            )
        )
    else:
        flags.append(
            NeuroFlag(NeuroFlagCode.LIVE_BRAINTOKEN_VERIFIED, "Evaluated on live BrainToken weights.")
        )

    prov = NeuroProvenance(
        function="enter_neuro.gates.audit_reconstruction_fidelity",
        claim_id=claim_id,
        params={
            "entry": window.entry,
            "min_r2": min_r2,
            "min_pearson_r": min_pearson_r,
            "min_observed_samples": min_observed_samples,
        },
        input_digests={
            "signal_mask": sha256_array(joint_mask),
        },
        backend_mode=decoded.backend_mode.value,
    )

    if n_obs < min_observed_samples:
        miss = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
        flags.append(
            NeuroFlag(
                NeuroFlagCode.RECONSTRUCTION_GATE_QUARANTINED,
                f"Observed samples ({n_obs}) below floor ({min_observed_samples}).",
            )
        )
        return NeuroResult(
            value=ReconstructionGateReport(
                entry=window.entry,
                status=GateVerdict.QUARANTINED_BOT_MISS,
                pearson_r=miss,
                r2=miss,
                nrmse=miss,
                observed_samples=n_obs,
                observed_fraction=obs_frac,
                min_r2_threshold=min_r2,
                min_pearson_r_threshold=min_pearson_r,
            ),
            flags=tuple(flags),
            provenance=prov,
        )

    raw_true = window.signal[joint_mask].astype(np.float64)
    if decoded.is_standardized_only:
        y_true = (raw_true - window.mean_offset) / window.std_scale
    else:
        y_true = raw_true
    y_hat = decoded.reconstructed[joint_mask].astype(np.float64)

    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_hat))):
        miss = NeuroLifted.missing(NeuroMissingReason.NON_FINITE)
        flags.append(
            NeuroFlag(
                NeuroFlagCode.RECONSTRUCTION_GATE_QUARANTINED,
                "Non-finite values encountered inside supposedly observed sample_mask.",
            )
        )
        return NeuroResult(
            value=ReconstructionGateReport(
                entry=window.entry,
                status=GateVerdict.QUARANTINED_BOT_MISS,
                pearson_r=miss,
                r2=miss,
                nrmse=miss,
                observed_samples=n_obs,
                observed_fraction=obs_frac,
                min_r2_threshold=min_r2,
                min_pearson_r_threshold=min_pearson_r,
            ),
            flags=tuple(flags),
            provenance=prov,
        )

    centered_true = y_true - float(np.mean(y_true))
    ss_tot = float(np.sum(centered_true * centered_true))
    ss_hat = float(np.sum((y_hat - float(np.mean(y_hat))) ** 2))

    if ss_tot <= 1e-24 or ss_hat <= 1e-24:
        miss = NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)
        flags.append(
            NeuroFlag(
                NeuroFlagCode.RECONSTRUCTION_GATE_QUARANTINED,
                "Flatline/zero-variance observed signal cannot certify reconstruction R^2.",
            )
        )
        return NeuroResult(
            value=ReconstructionGateReport(
                entry=window.entry,
                status=GateVerdict.QUARANTINED_BOT_MISS,
                pearson_r=miss,
                r2=miss,
                nrmse=miss,
                observed_samples=n_obs,
                observed_fraction=obs_frac,
                min_r2_threshold=min_r2,
                min_pearson_r_threshold=min_pearson_r,
            ),
            flags=tuple(flags),
            provenance=prov,
        )

    residuals = y_true - y_hat
    ss_res = float(np.sum(residuals * residuals))
    r2_val = 1.0 - (ss_res / ss_tot)
    pearson_val = float(
        np.sum(centered_true * (y_hat - float(np.mean(y_hat)))) / np.sqrt(ss_tot * ss_hat)
    )
    nrmse_val = float(np.sqrt(ss_res / ss_tot))

    passed = (r2_val >= min_r2) and (pearson_val >= min_pearson_r)
    if passed:
        flags.append(
            NeuroFlag(
                NeuroFlagCode.RECONSTRUCTION_GATE_PASSED,
                f"R^2={r2_val:.4f} >= {min_r2:.4f}, r={pearson_val:.4f} >= {min_pearson_r:.4f}.",
            )
        )
        verdict = GateVerdict.PASS
        r2_lifted = NeuroLifted.of(r2_val)
        r_lifted = NeuroLifted.of(pearson_val)
    else:
        reasons: list[NeuroMissingReason] = []
        if r2_val < min_r2:
            reasons.append(NeuroMissingReason.LOW_TOKEN_RECONSTRUCTION_R2)
        if pearson_val < min_pearson_r:
            reasons.append(NeuroMissingReason.LOW_TOKEN_RECONSTRUCTION_CORR)
        flags.append(
            NeuroFlag(
                NeuroFlagCode.RECONSTRUCTION_GATE_QUARANTINED,
                f"Quarantined: R^2={r2_val:.4f} (min {min_r2:.4f}), r={pearson_val:.4f} (min {min_pearson_r:.4f}).",
            )
        )
        verdict = GateVerdict.QUARANTINED_BOT_MISS
        r2_lifted = NeuroLifted.missing(*reasons)
        r_lifted = NeuroLifted.missing(*reasons)

    return NeuroResult(
        value=ReconstructionGateReport(
            entry=window.entry,
            status=verdict,
            pearson_r=r_lifted,
            r2=r2_lifted,
            nrmse=NeuroLifted.of(nrmse_val),
            observed_samples=n_obs,
            observed_fraction=obs_frac,
            min_r2_threshold=min_r2,
            min_pearson_r_threshold=min_pearson_r,
        ),
        flags=tuple(flags),
        provenance=prov,
    )
