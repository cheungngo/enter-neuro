"""Cross-species codebook firewalls, CKA/RSA alignment, circular nulls, and TOST washout."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from scipy import stats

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
from enter_neuro.adapter import EncodedTokens
from enter_neuro.registry import get_checkpoint_spec


class RawCodebookCompatibility(str, Enum):
    VALID_SAME_CHECKPOINT = "VALID_SAME_CHECKPOINT"
    VALID_SHARED_BEHAVIOR_CHECKPOINT = "VALID_SHARED_BEHAVIOR_CHECKPOINT"
    BLOCKED_SPECIES_INDEPENDENT_CHECKPOINTS = "BLOCKED_SPECIES_INDEPENDENT_CHECKPOINTS"


class TOSTVerdict(str, Enum):
    EQUIVALENT_RETURN_TO_BASELINE = "EQUIVALENT_RETURN_TO_BASELINE"
    PERSISTENT_SHIFT = "PERSISTENT_SHIFT"
    INCONCLUSIVE_UNDERPOWERED = "INCONCLUSIVE_UNDERPOWERED"
    QUARANTINED_BOT_MISS = "QUARANTINED_BOT_MISS"


@dataclass(frozen=True)
class RawCodebookAuditReport:
    status: RawCodebookCompatibility
    checkpoint_a: str
    checkpoint_b: str
    jaccard_codebook_overlap: NeuroLifted[float]
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "checkpoint_a": self.checkpoint_a,
            "checkpoint_b": self.checkpoint_b,
            "jaccard_codebook_overlap": self.jaccard_codebook_overlap.to_serializable(),
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class CrossSpeciesSecondOrderReport:
    species_a: str
    species_b: str
    n_conditions: int
    linear_cka: NeuroLifted[float]
    spearman_rsa: NeuroLifted[float]
    empirical_p_cka: NeuroLifted[float]
    empirical_p_rsa: NeuroLifted[float]
    n_permutations: int
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "species_a": self.species_a,
            "species_b": self.species_b,
            "n_conditions": self.n_conditions,
            "linear_cka": self.linear_cka.to_serializable(),
            "spearman_rsa": self.spearman_rsa.to_serializable(),
            "empirical_p_cka": self.empirical_p_cka.to_serializable(),
            "empirical_p_rsa": self.empirical_p_rsa.to_serializable(),
            "n_permutations": self.n_permutations,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class CircularNullReport:
    observed_r: NeuroLifted[float]
    empirical_p: NeuroLifted[float]
    null_q95_abs_r: NeuroLifted[float]
    n_timepoints: int
    n_permutations: int
    min_possible_p: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_r": self.observed_r.to_serializable(),
            "empirical_p": self.empirical_p.to_serializable(),
            "null_q95_abs_r": self.null_q95_abs_r.to_serializable(),
            "n_timepoints": self.n_timepoints,
            "n_permutations": self.n_permutations,
            "min_possible_p": self.min_possible_p,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class TOSTEquivalenceReport:
    verdict: TOSTVerdict
    mean_diff: NeuroLifted[float]
    se_diff: NeuroLifted[float]
    p_tost: NeuroLifted[float]
    p_nhst_diff: NeuroLifted[float]
    ci90_lower: NeuroLifted[float]
    ci90_upper: NeuroLifted[float]
    equivalence_margin: float
    n_units: int
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "mean_diff": self.mean_diff.to_serializable(),
            "se_diff": self.se_diff.to_serializable(),
            "p_tost": self.p_tost.to_serializable(),
            "p_nhst_diff": self.p_nhst_diff.to_serializable(),
            "ci90_lower": self.ci90_lower.to_serializable(),
            "ci90_upper": self.ci90_upper.to_serializable(),
            "equivalence_margin": self.equivalence_margin,
            "n_units": self.n_units,
            "bar_increment": self.bar_increment,
        }


def audit_raw_codebook_compatibility(
    tokens_a: EncodedTokens,
    tokens_b: EncodedTokens,
    *,
    claim_id: str = "NEURO-SPECIES-CODEBOOK-GUARD",
) -> NeuroResult[RawCodebookAuditReport]:
    """Firewall against comparing raw codebook indices [0..4095] across distinct species checkpoints.

    In BrainToken 1.0, `human`, `monkey`, and `mouse` neural checkpoints are trained
    independently: index #k in mouse/calcium is NOT semantically tied to index #k in
    human/eeg. Only within-checkpoint comparisons (e.g. human/eeg vs human/fmri_static)
    or `behavior/continuous` (shared cross-species weights) permit raw index overlap.
    """
    spec_a = get_checkpoint_spec(tokens_a.checkpoint)
    spec_b = get_checkpoint_spec(tokens_b.checkpoint)

    prov = NeuroProvenance(
        function="enter_neuro.firewalls.audit_raw_codebook_compatibility",
        claim_id=claim_id,
        params={
            "entry_a": tokens_a.entry,
            "entry_b": tokens_b.entry,
            "checkpoint_a": tokens_a.checkpoint,
            "checkpoint_b": tokens_b.checkpoint,
        },
        input_digests={
            "ids_a": sha256_array(tokens_a.ids),
            "ids_b": sha256_array(tokens_b.ids),
        },
        backend_mode=tokens_a.backend_mode.value,
    )

    same_digest = (
        tokens_a.checkpoint == tokens_b.checkpoint
        and tokens_a.checkpoint_sha256 == tokens_b.checkpoint_sha256
    )

    if not same_digest:
        miss = NeuroLifted.missing(NeuroMissingReason.SPECIES_INDEPENDENT_CODEBOOK_TRAP)
        return NeuroResult(
            value=RawCodebookAuditReport(
                status=RawCodebookCompatibility.BLOCKED_SPECIES_INDEPENDENT_CHECKPOINTS,
                checkpoint_a=tokens_a.checkpoint,
                checkpoint_b=tokens_b.checkpoint,
                jaccard_codebook_overlap=miss,
            ),
            flags=(
                NeuroFlag(
                    NeuroFlagCode.SPECIES_FIREWALL_BLOCKED,
                    f"Blocked raw codebook-ID comparison between {tokens_a.checkpoint} and {tokens_b.checkpoint}; use CKA/RSA.",
                ),
                NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Cross-species firewall audit."),
            ),
            provenance=prov,
        )

    if tokens_a.n_tokens == 0 or tokens_b.n_tokens == 0:
        miss = NeuroLifted.missing(NeuroMissingReason.EMPTY_TOKEN_SEQUENCE)
        status = (
            RawCodebookCompatibility.VALID_SHARED_BEHAVIOR_CHECKPOINT
            if spec_a.shared_across_species and spec_b.shared_across_species
            else RawCodebookCompatibility.VALID_SAME_CHECKPOINT
        )
        return NeuroResult(
            value=RawCodebookAuditReport(
                status=status,
                checkpoint_a=tokens_a.checkpoint,
                checkpoint_b=tokens_b.checkpoint,
                jaccard_codebook_overlap=miss,
            ),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Empty token sequence."),),
            provenance=prov,
        )

    per_cb_jacc: list[float] = []
    for c in range(tokens_a.ids.shape[1]):
        set_a = set(int(x) for x in tokens_a.ids[:, c])
        set_b = set(int(x) for x in tokens_b.ids[:, c])
        union_len = len(set_a | set_b)
        per_cb_jacc.append(float(len(set_a & set_b) / union_len) if union_len > 0 else 0.0)

    mean_jacc = NeuroLifted.of(float(np.mean(per_cb_jacc)))
    if spec_a.shared_across_species:
        verdict = RawCodebookCompatibility.VALID_SHARED_BEHAVIOR_CHECKPOINT
        flag = NeuroFlag(
            NeuroFlagCode.BEHAVIOR_SHARED_CHECKPOINT_VALID,
            "Shared braintoken-1221-behavior vocabulary across species.",
        )
    else:
        verdict = RawCodebookCompatibility.VALID_SAME_CHECKPOINT
        flag = NeuroFlag(
            NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL,
            f"Same checkpoint ({tokens_a.checkpoint}) cross-modal codebook comparison.",
        )

    return NeuroResult(
        value=RawCodebookAuditReport(
            status=verdict,
            checkpoint_a=tokens_a.checkpoint,
            checkpoint_b=tokens_b.checkpoint,
            jaccard_codebook_overlap=mean_jacc,
        ),
        flags=(flag,),
        provenance=prov,
    )


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - np.mean(X, axis=0, keepdims=True)
    Yc = Y - np.mean(Y, axis=0, keepdims=True)
    k_x = Xc @ Xc.T
    k_y = Yc @ Yc.T
    hsic_xy = float(np.sum(k_x * k_y))
    norm_x = float(np.linalg.norm(k_x, ord="fro"))
    norm_y = float(np.linalg.norm(k_y, ord="fro"))
    if norm_x <= 1e-18 or norm_y <= 1e-18:
        return float("nan")
    return hsic_xy / (norm_x * norm_y)


def _spearman_rsa(X: np.ndarray, Y: np.ndarray) -> float:
    m = X.shape[0]
    tri = np.triu_indices(m, k=1)
    dx = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)[tri]
    dy = np.linalg.norm(Y[:, None, :] - Y[None, :, :], axis=-1)[tri]
    if float(np.std(dx)) <= 1e-15 or float(np.std(dy)) <= 1e-15:
        return float("nan")
    res = stats.spearmanr(dx, dy)
    return float(res.statistic)


def cross_species_cka_rsa_audit(
    condition_latents_a: np.ndarray,
    condition_latents_b: np.ndarray,
    *,
    species_a: str,
    species_b: str,
    n_permutations: int = 500,
    rng_seed: int = 20261229,
    claim_id: str = "NEURO-CROSS-SPECIES-CKA-RSA",
) -> NeuroResult[CrossSpeciesSecondOrderReport]:
    """Second-order CKA and RDM Spearman RSA across >= 5 matched experimental states/conditions.

    Validates translational neural geometry across `mouse`, `monkey`, and `human`
    checkpoints without comparing raw species-specific codebook IDs.
    """
    A = np.asarray(condition_latents_a, dtype=np.float64)
    B = np.asarray(condition_latents_b, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[0]:
        raise ValueError("condition_latents_a and condition_latents_b must be 2D with matching condition rows.")
    m = A.shape[0]
    if n_permutations < 19:
        raise ValueError("n_permutations must be >= 19.")

    prov = NeuroProvenance(
        function="enter_neuro.firewalls.cross_species_cka_rsa_audit",
        claim_id=claim_id,
        params={
            "species_a": species_a,
            "species_b": species_b,
            "n_conditions": m,
            "n_permutations": n_permutations,
            "rng_seed": rng_seed,
        },
        input_digests={"A": sha256_array(A), "B": sha256_array(B)},
        backend_mode="SECOND_ORDER_GEOMETRY",
    )

    if m < 5:
        miss = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
        return NeuroResult(
            value=CrossSpeciesSecondOrderReport(
                species_a=species_a,
                species_b=species_b,
                n_conditions=m,
                linear_cka=miss,
                spearman_rsa=miss,
                empirical_p_cka=miss,
                empirical_p_rsa=miss,
                n_permutations=n_permutations,
            ),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Requires >= 5 conditions for RSA/CKA."),),
            provenance=prov,
        )

    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        miss = NeuroLifted.missing(NeuroMissingReason.NON_FINITE)
        return NeuroResult(
            value=CrossSpeciesSecondOrderReport(
                species_a=species_a,
                species_b=species_b,
                n_conditions=m,
                linear_cka=miss,
                spearman_rsa=miss,
                empirical_p_cka=miss,
                empirical_p_rsa=miss,
                n_permutations=n_permutations,
            ),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Non-finite condition centroids."),),
            provenance=prov,
        )

    obs_cka = _linear_cka(A, B)
    obs_rsa = _spearman_rsa(A, B)
    if not (math.isfinite(obs_cka) and math.isfinite(obs_rsa)):
        miss = NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)
        return NeuroResult(
            value=CrossSpeciesSecondOrderReport(
                species_a=species_a,
                species_b=species_b,
                n_conditions=m,
                linear_cka=miss,
                spearman_rsa=miss,
                empirical_p_cka=miss,
                empirical_p_rsa=miss,
                n_permutations=n_permutations,
            ),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Zero-variance condition geometry."),),
            provenance=prov,
        )

    rng = np.random.default_rng(rng_seed)
    ge_cka = 0
    ge_rsa = 0
    for _ in range(n_permutations):
        perm = rng.permutation(m)
        Bp = B[perm]
        if _linear_cka(A, Bp) >= obs_cka - 1e-12:
            ge_cka += 1
        if abs(_spearman_rsa(A, Bp)) >= abs(obs_rsa) - 1e-12:
            ge_rsa += 1

    p_cka = float((1 + ge_cka) / (1 + n_permutations))
    p_rsa = float((1 + ge_rsa) / (1 + n_permutations))

    return NeuroResult(
        value=CrossSpeciesSecondOrderReport(
            species_a=species_a,
            species_b=species_b,
            n_conditions=m,
            linear_cka=NeuroLifted.of(obs_cka),
            spearman_rsa=NeuroLifted.of(obs_rsa),
            empirical_p_cka=NeuroLifted.of(p_cka),
            empirical_p_rsa=NeuroLifted.of(p_rsa),
            n_permutations=n_permutations,
        ),
        flags=(
            NeuroFlag(
                NeuroFlagCode.CROSS_SPECIES_SECOND_ORDER_VALID,
                "Second-order CKA & Spearman RSA avoids raw codebook-ID equivalence assumption.",
            ),
            NeuroFlag(NeuroFlagCode.PERMUTATION_CALIBRATED, f"B={n_permutations} condition permutations."),
            NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Computational cross-species alignment."),
        ),
        provenance=prov,
    )


def circular_timeshift_null_firewall(
    series_x: np.ndarray,
    series_y: np.ndarray,
    *,
    n_permutations: int = 500,
    min_shift: int = 4,
    rng_seed: int = 20261229,
    claim_id: str = "NEURO-CIRCULAR-NULL",
) -> NeuroResult[CircularNullReport]:
    """Circular time-shift permutation firewall preserving marginal spectra and autocorrelation.

    Enforces minimum empirical p = 1 / (1 + n_permutations) (NEURO-INV-006).
    """
    x = np.asarray(series_x, dtype=np.float64).reshape(-1)
    y = np.asarray(series_y, dtype=np.float64).reshape(-1)
    if x.size != y.size:
        raise ValueError("series_x and series_y must have equal length.")
    t_len = x.size
    min_p = 1.0 / float(1 + n_permutations)

    prov = NeuroProvenance(
        function="enter_neuro.firewalls.circular_timeshift_null_firewall",
        claim_id=claim_id,
        params={"n_timepoints": t_len, "n_permutations": n_permutations, "min_shift": min_shift},
        input_digests={"x": sha256_array(x), "y": sha256_array(y)},
        backend_mode="CIRCULAR_TIMESHIFT_PERMUTATION",
    )

    if t_len < 2 * min_shift + 4:
        miss = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
        return NeuroResult(
            value=CircularNullReport(miss, miss, miss, t_len, n_permutations, min_p),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Series too short for circular shift."),),
            provenance=prov,
        )

    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        miss = NeuroLifted.missing(NeuroMissingReason.NON_FINITE)
        return NeuroResult(
            value=CircularNullReport(miss, miss, miss, t_len, n_permutations, min_p),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Non-finite time series."),),
            provenance=prov,
        )

    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    nx = float(np.linalg.norm(xc))
    ny = float(np.linalg.norm(yc))
    if nx <= 1e-18 or ny <= 1e-18:
        miss = NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)
        return NeuroResult(
            value=CircularNullReport(miss, miss, miss, t_len, n_permutations, min_p),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Zero-variance time series."),),
            provenance=prov,
        )

    denom = nx * ny
    obs_r = float(np.dot(xc, yc) / denom)
    rng = np.random.default_rng(rng_seed)
    valid_shifts = np.arange(min_shift, t_len - min_shift + 1, dtype=np.int64)
    chosen_shifts = rng.choice(valid_shifts, size=n_permutations, replace=True)

    null_abs = np.empty(n_permutations, dtype=np.float64)
    ge_count = 0
    for i, s in enumerate(chosen_shifts):
        y_shift = np.roll(yc, int(s))
        r_perm = float(np.dot(xc, y_shift) / denom)
        null_abs[i] = abs(r_perm)
        if abs(r_perm) >= abs(obs_r) - 1e-12:
            ge_count += 1

    emp_p = float((1 + ge_count) / (1 + n_permutations))
    q95 = float(np.quantile(null_abs, 0.95))

    return NeuroResult(
        value=CircularNullReport(
            observed_r=NeuroLifted.of(obs_r),
            empirical_p=NeuroLifted.of(emp_p),
            null_q95_abs_r=NeuroLifted.of(q95),
            n_timepoints=t_len,
            n_permutations=n_permutations,
            min_possible_p=min_p,
        ),
        flags=(
            NeuroFlag(NeuroFlagCode.PERMUTATION_CALIBRATED, f"Circular time-shift B={n_permutations}."),
            NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Temporal correlation audit."),
        ),
        provenance=prov,
    )


def vpvnp_neuro_bridge_0_audit(
    *,
    n_pairs: int = 100,
    n_timepoints: int = 128,
    ar1_phi: float = 0.7,
    alpha: float = 0.05,
    rng_seed: int = 20261229,
) -> dict[str, Any]:
    """VPVNP-Neuro-Bridge-0 pure-null negative-control audit on autocorrelated AR(1) token series."""
    rng = np.random.default_rng(rng_seed)
    false_positives = 0
    for i in range(n_pairs):
        eps_x = rng.standard_normal(n_timepoints)
        eps_y = rng.standard_normal(n_timepoints)
        x = np.zeros(n_timepoints, dtype=np.float64)
        y = np.zeros(n_timepoints, dtype=np.float64)
        x[0] = eps_x[0]
        y[0] = eps_y[0]
        for t in range(1, n_timepoints):
            x[t] = ar1_phi * x[t - 1] + eps_x[t]
            y[t] = ar1_phi * y[t - 1] + eps_y[t]
        rep = circular_timeshift_null_firewall(
            x, y, n_permutations=199, min_shift=6, rng_seed=rng_seed + i + 1
        ).value
        if rep.empirical_p.is_present and rep.empirical_p.unwrap() <= alpha:
            false_positives += 1

    fpr = float(false_positives / n_pairs)
    # Binomial 99% upper tolerance around nominal alpha=0.05 for finite n_pairs
    se_binom = math.sqrt(alpha * (1.0 - alpha) / n_pairs)
    calibrated = fpr <= (alpha + 2.58 * se_binom)
    return {
        "audit_id": "VPVNP-Neuro-Bridge-0",
        "n_pairs": n_pairs,
        "ar1_phi": ar1_phi,
        "alpha": alpha,
        "empirical_fpr": fpr,
        "calibrated": calibrated,
        "bar_increment": BAR_INCREMENT,
    }


def token_washout_tost(
    baseline_scores: np.ndarray,
    post_washout_scores: np.ndarray,
    *,
    equivalence_margin: float,
    paired: bool = True,
    alpha: float = 0.05,
    claim_id: str = "NEURO-WASHOUT-TOST",
) -> NeuroResult[TOSTEquivalenceReport]:
    """Two One-Sided Tests (TOST) equivalence audit for pharmacological/sleep recovery.

    Never interprets non-significant difference p >= 0.05 as equivalence (ENT303).
    """
    if equivalence_margin <= 0.0 or not math.isfinite(equivalence_margin):
        raise ValueError("equivalence_margin must be finite and strictly positive.")
    b_arr = np.asarray(baseline_scores, dtype=np.float64).reshape(-1)
    w_arr = np.asarray(post_washout_scores, dtype=np.float64).reshape(-1)
    if paired and b_arr.size != w_arr.size:
        raise ValueError("Paired TOST requires equal-length baseline and post_washout arrays.")

    n_units = int(b_arr.size if paired else min(b_arr.size, w_arr.size))
    prov = NeuroProvenance(
        function="enter_neuro.firewalls.token_washout_tost",
        claim_id=claim_id,
        params={"equivalence_margin": equivalence_margin, "paired": paired, "alpha": alpha},
        input_digests={"baseline": sha256_array(b_arr), "washout": sha256_array(w_arr)},
        backend_mode="EXACT_STUDENT_TOST",
    )

    if n_units < 4 or not (np.all(np.isfinite(b_arr)) and np.all(np.isfinite(w_arr))):
        reason = (
            NeuroMissingReason.INSUFFICIENT_DONORS
            if n_units < 4
            else NeuroMissingReason.NON_FINITE
        )
        miss = NeuroLifted.missing(reason)
        return NeuroResult(
            value=TOSTEquivalenceReport(
                verdict=TOSTVerdict.QUARANTINED_BOT_MISS,
                mean_diff=miss,
                se_diff=miss,
                p_tost=miss,
                p_nhst_diff=miss,
                ci90_lower=miss,
                ci90_upper=miss,
                equivalence_margin=equivalence_margin,
                n_units=n_units,
            ),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Quarantined TOST inputs."),),
            provenance=prov,
        )

    if paired:
        diffs = w_arr - b_arr
        mean_d = float(np.mean(diffs))
        sd_d = float(np.std(diffs, ddof=1))
        se_d = sd_d / math.sqrt(b_arr.size)
        df = float(b_arr.size - 1)
    else:
        mean_d = float(np.mean(w_arr) - np.mean(b_arr))
        var_b = float(np.var(b_arr, ddof=1))
        var_w = float(np.var(w_arr, ddof=1))
        se_sq = (var_b / b_arr.size) + (var_w / w_arr.size)
        se_d = math.sqrt(se_sq)
        if se_sq > 0.0:
            num = se_sq * se_sq
            den = ((var_b / b_arr.size) ** 2) / (b_arr.size - 1) + (
                (var_w / w_arr.size) ** 2
            ) / (w_arr.size - 1)
            df = num / den if den > 0.0 else float(b_arr.size + w_arr.size - 2)
        else:
            df = float(b_arr.size + w_arr.size - 2)

    if not math.isfinite(se_d) or se_d <= 0.0:
        miss = NeuroLifted.missing(NeuroMissingReason.ZERO_STANDARD_ERROR)
        return NeuroResult(
            value=TOSTEquivalenceReport(
                verdict=TOSTVerdict.QUARANTINED_BOT_MISS,
                mean_diff=NeuroLifted.of(mean_d),
                se_diff=miss,
                p_tost=miss,
                p_nhst_diff=miss,
                ci90_lower=miss,
                ci90_upper=miss,
                equivalence_margin=equivalence_margin,
                n_units=n_units,
            ),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Zero SE in TOST."),),
            provenance=prov,
        )

    # H01: mean_d <= -margin  vs  H11: mean_d > -margin
    t_lower = (mean_d + equivalence_margin) / se_d
    p_lower = float(stats.t.sf(t_lower, df=df))
    # H02: mean_d >= +margin  vs  H12: mean_d < +margin
    t_upper = (mean_d - equivalence_margin) / se_d
    p_upper = float(stats.t.cdf(t_upper, df=df))

    p_tost = max(p_lower, p_upper)
    p_nhst = float(2.0 * stats.t.sf(abs(mean_d / se_d), df=df))

    t_crit_90 = float(stats.t.ppf(1.0 - alpha, df=df))
    ci_lo = mean_d - t_crit_90 * se_d
    ci_hi = mean_d + t_crit_90 * se_d

    if p_tost < alpha:
        verdict = TOSTVerdict.EQUIVALENT_RETURN_TO_BASELINE
        flag = NeuroFlag(
            NeuroFlagCode.TOST_EQUIVALENCE_DECLARED,
            f"p_TOST={p_tost:.4g} < {alpha} within [-{equivalence_margin}, +{equivalence_margin}].",
        )
    elif p_nhst < alpha:
        verdict = TOSTVerdict.PERSISTENT_SHIFT
        flag = NeuroFlag(
            NeuroFlagCode.TOST_NON_EQUIVALENT,
            f"Persistent shift detected: p_diff={p_nhst:.4g}, p_TOST={p_tost:.4g}.",
        )
    else:
        verdict = TOSTVerdict.INCONCLUSIVE_UNDERPOWERED
        flag = NeuroFlag(
            NeuroFlagCode.TOST_NON_EQUIVALENT,
            "Neither equivalent nor significantly shifted (underpowered).",
        )

    return NeuroResult(
        value=TOSTEquivalenceReport(
            verdict=verdict,
            mean_diff=NeuroLifted.of(mean_d),
            se_diff=NeuroLifted.of(se_d),
            p_tost=NeuroLifted.of(p_tost),
            p_nhst_diff=NeuroLifted.of(p_nhst),
            ci90_lower=NeuroLifted.of(ci_lo),
            ci90_upper=NeuroLifted.of(ci_hi),
            equivalence_margin=equivalence_margin,
            n_units=n_units,
        ),
        flags=(flag, NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Washout equivalence audit.")),
        provenance=prov,
    )
