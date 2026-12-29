"""Donor-aware neural token summaries, genuine Bell-McCaffrey CR2 OLS, and Huber IRLS."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import linalg, stats

from enter_neuro._compat import (
    HAS_ENTER_CELL,
    NeuroFlag,
    NeuroFlagCode,
    NeuroLifted,
    NeuroMissingReason,
    NeuroProvenance,
    NeuroResult,
    sha256_array,
)
from enter_neuro._version import BAR_INCREMENT
from enter_neuro.adapter import BackendMode, BraintokenAdapter, EncodedTokens
from enter_neuro.registry import CODEBOOK_SIZE, LATENT_DIM, N_CODEBOOKS


@dataclass(frozen=True)
class WindowTokenSummary:
    donor_id: str
    session_id: str
    entry: str
    checkpoint: str
    n_tokens: int
    codebook_entropies: tuple[NeuroLifted[float], ...]
    mean_codebook_entropy: NeuroLifted[float]
    temporal_transition_rate: NeuroLifted[float]
    latent_effective_rank: NeuroLifted[float]
    latent_rms_velocity: NeuroLifted[float]
    latent_centroid_64d: tuple[float, ...] | None
    checkpoint_sha256: str
    backend_mode: BackendMode
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "donor_id": self.donor_id,
            "session_id": self.session_id,
            "entry": self.entry,
            "checkpoint": self.checkpoint,
            "n_tokens": self.n_tokens,
            "codebook_entropies": [x.to_serializable() for x in self.codebook_entropies],
            "mean_codebook_entropy": self.mean_codebook_entropy.to_serializable(),
            "temporal_transition_rate": self.temporal_transition_rate.to_serializable(),
            "latent_effective_rank": self.latent_effective_rank.to_serializable(),
            "latent_rms_velocity": self.latent_rms_velocity.to_serializable(),
            "latent_centroid_64d": (
                list(self.latent_centroid_64d)
                if self.latent_centroid_64d is not None
                else "bot_MISS[EMPTY_TOKEN_SEQUENCE]"
            ),
            "checkpoint_sha256": self.checkpoint_sha256,
            "backend_mode": self.backend_mode.value,
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class DonorTokenPseudobulk:
    donor_id: str
    entry: str
    checkpoint: str
    n_windows: int
    total_tokens: int
    mean_codebook_entropy: NeuroLifted[float]
    temporal_transition_rate: NeuroLifted[float]
    latent_effective_rank: NeuroLifted[float]
    latent_rms_velocity: NeuroLifted[float]
    latent_centroid_64d: tuple[float, ...] | None
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "donor_id": self.donor_id,
            "entry": self.entry,
            "checkpoint": self.checkpoint,
            "n_windows": self.n_windows,
            "total_tokens": self.total_tokens,
            "mean_codebook_entropy": self.mean_codebook_entropy.to_serializable(),
            "temporal_transition_rate": self.temporal_transition_rate.to_serializable(),
            "latent_effective_rank": self.latent_effective_rank.to_serializable(),
            "latent_rms_velocity": self.latent_rms_velocity.to_serializable(),
            "latent_centroid_64d": (
                list(self.latent_centroid_64d)
                if self.latent_centroid_64d is not None
                else "bot_MISS[EMPTY_TOKEN_SEQUENCE]"
            ),
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class DonorCR2OLSReport:
    beta: tuple[NeuroLifted[float], ...]
    se: tuple[NeuroLifted[float], ...]
    t_stat: tuple[NeuroLifted[float], ...]
    p_value: tuple[NeuroLifted[float], ...]
    df_satterthwaite: tuple[NeuroLifted[float], ...]
    n_observations: int
    n_independent_donors: int
    delegated_to_enter_cell: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "beta": [x.to_serializable() for x in self.beta],
            "se": [x.to_serializable() for x in self.se],
            "t_stat": [x.to_serializable() for x in self.t_stat],
            "p_value": [x.to_serializable() for x in self.p_value],
            "df_satterthwaite": [x.to_serializable() for x in self.df_satterthwaite],
            "n_observations": self.n_observations,
            "n_independent_donors": self.n_independent_donors,
            "delegated_to_enter_cell": self.delegated_to_enter_cell,
            "bar_increment": self.bar_increment,
        }


def _normalized_shannon_entropy(codes_1d: np.ndarray) -> float:
    _, counts = np.unique(codes_1d, return_counts=True)
    probs = counts.astype(np.float64) / float(codes_1d.size)
    raw_h = -float(np.sum(probs * np.log2(probs)))
    return raw_h / math.log2(CODEBOOK_SIZE)


def _effective_participation_rank(latents: np.ndarray) -> NeuroLifted[float]:
    if latents.shape[0] < 2:
        return NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
    centered = latents.astype(np.float64) - np.mean(latents.astype(np.float64), axis=0, keepdims=True)
    svals = linalg.svdvals(centered)
    lam = svals * svals
    total = float(np.sum(lam))
    denom = float(np.sum(lam * lam))
    if total <= 1e-20 or denom <= 1e-24:
        return NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)
    return NeuroLifted.of((total * total) / denom)


def summarize_encoded_window(
    tokens: EncodedTokens,
    *,
    donor_id: str,
    session_id: str = "S0",
    adapter: BraintokenAdapter | None = None,
    claim_id: str = "NEURO-WINDOW-SUMMARY",
) -> NeuroResult[WindowTokenSummary]:
    """Compute leak-free codebook entropy, temporal transition, and 64-D latent summaries."""
    flags: list[NeuroFlag] = [
        NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Token window endophenotype summary.")
    ]
    if tokens.backend_mode is BackendMode.DETERMINISTIC_PQ_REFERENCE:
        flags.append(
            NeuroFlag(NeuroFlagCode.REFERENCE_BACKEND_ONLY, "Deterministic PQ reference tokens.")
        )
    else:
        flags.append(
            NeuroFlag(NeuroFlagCode.LIVE_BRAINTOKEN_VERIFIED, "Live BrainToken tokens.")
        )

    prov = NeuroProvenance(
        function="enter_neuro.summaries.summarize_encoded_window",
        claim_id=claim_id,
        params={"donor_id": donor_id, "session_id": session_id, "entry": tokens.entry},
        input_digests={"ids": sha256_array(tokens.ids)},
        backend_mode=tokens.backend_mode.value,
    )

    if tokens.n_tokens == 0:
        miss = NeuroLifted.missing(NeuroMissingReason.EMPTY_TOKEN_SEQUENCE)
        return NeuroResult(
            value=WindowTokenSummary(
                donor_id=donor_id,
                session_id=session_id,
                entry=tokens.entry,
                checkpoint=tokens.checkpoint,
                n_tokens=0,
                codebook_entropies=tuple(miss for _ in range(N_CODEBOOKS)),
                mean_codebook_entropy=miss,
                temporal_transition_rate=miss,
                latent_effective_rank=miss,
                latent_rms_velocity=miss,
                latent_centroid_64d=None,
                checkpoint_sha256=tokens.checkpoint_sha256,
                backend_mode=tokens.backend_mode,
            ),
            flags=tuple(flags),
            provenance=prov,
        )

    cb_entropies = [
        NeuroLifted.of(_normalized_shannon_entropy(tokens.ids[:, c])) for c in range(N_CODEBOOKS)
    ]
    mean_ent = NeuroLifted.of(float(np.mean([e.unwrap() for e in cb_entropies])))

    if tokens.n_tokens >= 2:
        # Fraction of codebook entries that change across adjacent row-major patches
        diffs = tokens.ids[1:] != tokens.ids[:-1]
        trans_rate = NeuroLifted.of(float(np.mean(diffs)))
    else:
        trans_rate = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)

    latents: np.ndarray | None = None
    if tokens.prequant is not None:
        latents = tokens.prequant.astype(np.float64)
    elif adapter is not None:
        latents = adapter.codebook_vectors(tokens.ids).astype(np.float64)

    if latents is not None and latents.shape == (tokens.n_tokens, LATENT_DIM):
        eff_rank = _effective_participation_rank(latents)
        centroid = tuple(float(x) for x in np.mean(latents, axis=0))
        if tokens.n_tokens >= 2:
            step_norms = np.linalg.norm(latents[1:] - latents[:-1], axis=-1)
            rms_vel = NeuroLifted.of(float(np.sqrt(np.mean(step_norms * step_norms))))
        else:
            rms_vel = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
    else:
        eff_rank = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
        rms_vel = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
        centroid = None

    return NeuroResult(
        value=WindowTokenSummary(
            donor_id=donor_id,
            session_id=session_id,
            entry=tokens.entry,
            checkpoint=tokens.checkpoint,
            n_tokens=tokens.n_tokens,
            codebook_entropies=tuple(cb_entropies),
            mean_codebook_entropy=mean_ent,
            temporal_transition_rate=trans_rate,
            latent_effective_rank=eff_rank,
            latent_rms_velocity=rms_vel,
            latent_centroid_64d=centroid,
            checkpoint_sha256=tokens.checkpoint_sha256,
            backend_mode=tokens.backend_mode,
        ),
        flags=tuple(flags),
        provenance=prov,
    )


def aggregate_donor_pseudobulk(
    window_summaries: Sequence[WindowTokenSummary],
    *,
    min_tokens_per_donor: int = 4,
) -> tuple[DonorTokenPseudobulk, ...]:
    """Aggregate multi-window summaries to donor-level pseudobulk weighted by n_tokens."""
    if not window_summaries:
        return ()

    grouped: dict[str, list[WindowTokenSummary]] = {}
    for ws in window_summaries:
        if ws.donor_id not in grouped:
            grouped[ws.donor_id] = []
        grouped[ws.donor_id].append(ws)

    results: list[DonorTokenPseudobulk] = []
    for donor_id in sorted(grouped):
        items = grouped[donor_id]
        entry0 = items[0].entry
        ckpt0 = items[0].checkpoint
        for it in items:
            if it.entry != entry0 or it.checkpoint != ckpt0:
                raise ValueError(
                    f"Cannot pool heterogeneous entries within donor {donor_id!r}: {it.entry} vs {entry0}."
                )

        total_tok = sum(it.n_tokens for it in items)
        if total_tok < min_tokens_per_donor:
            miss = NeuroLifted.missing(NeuroMissingReason.EMPTY_TOKEN_SEQUENCE)
            results.append(
                DonorTokenPseudobulk(
                    donor_id=donor_id,
                    entry=entry0,
                    checkpoint=ckpt0,
                    n_windows=len(items),
                    total_tokens=total_tok,
                    mean_codebook_entropy=miss,
                    temporal_transition_rate=miss,
                    latent_effective_rank=miss,
                    latent_rms_velocity=miss,
                    latent_centroid_64d=None,
                )
            )
            continue

        def _weighted_lifted(getter: Any) -> NeuroLifted[float]:
            vals: list[float] = []
            weights: list[float] = []
            for it in items:
                lv = getter(it)
                if lv.is_present and it.n_tokens > 0:
                    vals.append(float(lv.unwrap()))
                    weights.append(float(it.n_tokens))
            if not vals:
                return NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_OBSERVED_SAMPLES)
            w_arr = np.asarray(weights, dtype=np.float64)
            v_arr = np.asarray(vals, dtype=np.float64)
            return NeuroLifted.of(float(np.sum(w_arr * v_arr) / np.sum(w_arr)))

        c_vecs: list[np.ndarray] = []
        c_weights: list[float] = []
        for it in items:
            if it.latent_centroid_64d is not None and it.n_tokens > 0:
                c_vecs.append(np.asarray(it.latent_centroid_64d, dtype=np.float64))
                c_weights.append(float(it.n_tokens))
        if c_vecs:
            cw = np.asarray(c_weights, dtype=np.float64)[:, None]
            cm = np.sum(np.stack(c_vecs, axis=0) * cw, axis=0) / float(np.sum(cw))
            centroid_out: tuple[float, ...] | None = tuple(float(x) for x in cm)
        else:
            centroid_out = None

        results.append(
            DonorTokenPseudobulk(
                donor_id=donor_id,
                entry=entry0,
                checkpoint=ckpt0,
                n_windows=len(items),
                total_tokens=total_tok,
                mean_codebook_entropy=_weighted_lifted(lambda s: s.mean_codebook_entropy),
                temporal_transition_rate=_weighted_lifted(lambda s: s.temporal_transition_rate),
                latent_effective_rank=_weighted_lifted(lambda s: s.latent_effective_rank),
                latent_rms_velocity=_weighted_lifted(lambda s: s.latent_rms_velocity),
                latent_centroid_64d=centroid_out,
            )
        )

    return tuple(results)


def _inv_sqrt_psd(mat: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    vals, vecs = linalg.eigh(mat)
    clipped = np.clip(vals, eps, None)
    return (vecs * (1.0 / np.sqrt(clipped))) @ vecs.T


def donor_clustered_token_ols(
    X: np.ndarray,
    y: np.ndarray,
    donor_ids: Sequence[Any],
    *,
    prefer_enter_cell: bool = True,
    claim_id: str = "NEURO-CR2-OLS",
) -> NeuroResult[DonorCR2OLSReport]:
    """Fit genuine Bell-McCaffrey (2002) CR2 cluster-robust OLS across repeated windows/channels.

    Delegates to `enter_cell.donor_clustered_ols(variance_kind=CR2)` when installed and
    requested, or executes exact standalone Bell-McCaffrey CR2 + Satterthwaite df.
    Fails closed via NeuroLifted.missing(...) on rank deficiency, < k+2 donors, or zero SE.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.size:
        raise ValueError("X must be 2D and y must be 1D with matching row counts.")
    n, k = X_arr.shape
    if len(donor_ids) != n:
        raise ValueError("donor_ids length must match X row count.")

    donor_labels = [str(d) for d in donor_ids]
    unique_donors = list(dict.fromkeys(donor_labels))
    g_count = len(unique_donors)

    prov = NeuroProvenance(
        function="enter_neuro.summaries.donor_clustered_token_ols",
        claim_id=claim_id,
        params={"n_obs": n, "n_params": k, "n_donors": g_count},
        input_digests={"X": sha256_array(X_arr), "y": sha256_array(y_arr)},
        backend_mode="ENTER_CELL_CR2" if (HAS_ENTER_CELL and prefer_enter_cell) else "STANDALONE_CR2",
    )

    if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(y_arr))):
        miss = tuple(NeuroLifted.missing(NeuroMissingReason.NON_FINITE) for _ in range(k))
        return NeuroResult(
            value=DonorCR2OLSReport(miss, miss, miss, miss, miss, n, g_count, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Non-finite regression inputs."),),
            provenance=prov,
        )

    if g_count < k + 2:
        miss = tuple(NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_DONORS) for _ in range(k))
        return NeuroResult(
            value=DonorCR2OLSReport(miss, miss, miss, miss, miss, n, g_count, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Insufficient independent donors."),),
            provenance=prov,
        )

    rank = int(np.linalg.matrix_rank(X_arr))
    if rank < k:
        miss = tuple(NeuroLifted.missing(NeuroMissingReason.RANK_DEFICIENT_DESIGN) for _ in range(k))
        return NeuroResult(
            value=DonorCR2OLSReport(miss, miss, miss, miss, miss, n, g_count, False),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Rank-deficient design matrix."),),
            provenance=prov,
        )

    if HAS_ENTER_CELL and prefer_enter_cell:
        import enter_cell as ec

        ec_res = ec.donor_clustered_ols(
            X_arr, y_arr, donor_labels, variance_kind=ec.ClusterVarianceKind.CR2
        )
        betas: list[NeuroLifted[float]] = []
        ses: list[NeuroLifted[float]] = []
        tstats: list[NeuroLifted[float]] = []
        pvals: list[NeuroLifted[float]] = []
        dfs: list[NeuroLifted[float]] = []
        for j in range(k):
            se_j = float(ec_res.se[j])
            if not math.isfinite(se_j) or se_j <= 0.0:
                z_miss = NeuroLifted.missing(NeuroMissingReason.ZERO_STANDARD_ERROR)
                betas.append(NeuroLifted.of(ec_res.beta[j]))
                ses.append(z_miss)
                tstats.append(z_miss)
                pvals.append(z_miss)
                dfs.append(z_miss)
            else:
                betas.append(NeuroLifted.of(ec_res.beta[j]))
                ses.append(NeuroLifted.of(se_j))
                tstats.append(NeuroLifted.of(ec_res.t_stat[j]))
                pvals.append(NeuroLifted.of(ec_res.p_value[j]))
                dfs.append(NeuroLifted.of(ec_res.df))
        return NeuroResult(
            value=DonorCR2OLSReport(
                beta=tuple(betas),
                se=tuple(ses),
                t_stat=tuple(tstats),
                p_value=tuple(pvals),
                df_satterthwaite=tuple(dfs),
                n_observations=n,
                n_independent_donors=g_count,
                delegated_to_enter_cell=True,
            ),
            flags=(
                NeuroFlag(NeuroFlagCode.ENTER_CELL_DELEGATED, "Delegated to enter_cell.donor_clustered_ols."),
                NeuroFlag(NeuroFlagCode.CR2_BELL_MCCAFFREY_APPLIED, "Genuine Bell-McCaffrey CR2."),
                NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Computational donor inference."),
            ),
            provenance=prov,
        )

    # Standalone genuine Bell-McCaffrey (2002) CR2 + exact Satterthwaite degrees of freedom
    xtx_inv = linalg.inv(X_arr.T @ X_arr)
    beta_vec = xtx_inv @ (X_arr.T @ y_arr)
    resid = y_arr - (X_arr @ beta_vec)
    p_proj = np.eye(n) - X_arr @ xtx_inv @ X_arr.T

    cluster_indices = [
        np.flatnonzero(np.asarray([d == u for d in donor_labels], dtype=bool))
        for u in unique_donors
    ]

    meat = np.zeros((k, k), dtype=np.float64)
    a_matrices: list[np.ndarray] = []
    for idx in cluster_indices:
        x_g = X_arr[idx]
        e_g = resid[idx]
        h_gg = x_g @ xtx_inv @ x_g.T
        adj_g = _inv_sqrt_psd(np.eye(idx.size) - h_gg)
        u_g = x_g.T @ (adj_g @ e_g)
        meat = meat + np.outer(u_g, u_g)

        # Bell-McCaffrey Satterthwaite sensitivity block P_g^T (I - H_gg)^{-1/2} X_g (X^T X)^{-1}
        p_g_rows = p_proj[idx, :]  # [n_g, n]
        a_g = p_g_rows.T @ (adj_g @ x_g @ xtx_inv)  # [n, k]
        a_matrices.append(a_g)

    vcov_cr2 = xtx_inv @ meat @ xtx_inv

    betas_out: list[NeuroLifted[float]] = []
    ses_out: list[NeuroLifted[float]] = []
    t_out: list[NeuroLifted[float]] = []
    p_out: list[NeuroLifted[float]] = []
    df_out: list[NeuroLifted[float]] = []

    for j in range(k):
        var_j = float(vcov_cr2[j, j])
        b_j = float(beta_vec[j])
        betas_out.append(NeuroLifted.of(b_j))
        if not math.isfinite(var_j) or var_j <= 0.0:
            z_miss = NeuroLifted.missing(NeuroMissingReason.ZERO_STANDARD_ERROR)
            ses_out.append(z_miss)
            t_out.append(z_miss)
            p_out.append(z_miss)
            df_out.append(z_miss)
            continue

        se_j = math.sqrt(var_j)
        # Satterthwaite df via Gram matrix of g_s = A_s[:, j]
        g_vecs = np.column_stack([a_mat[:, j] for a_mat in a_matrices])  # [n, G]
        gram = g_vecs.T @ g_vecs  # [G, G] with identical nonzero eigenvalues to sum_s g_s g_s^T
        eigs = np.clip(linalg.eigvalsh(gram), 0.0, None)
        tr_sq = float(np.sum(eigs)) ** 2
        sum_sq = float(np.sum(eigs * eigs))
        df_j = (tr_sq / sum_sq) if sum_sq > 1e-24 else float(g_count - 1)
        df_j = max(1.0, min(df_j, float(g_count - 1)))

        t_j = b_j / se_j
        p_j = float(2.0 * stats.t.sf(abs(t_j), df=df_j))

        ses_out.append(NeuroLifted.of(se_j))
        t_out.append(NeuroLifted.of(t_j))
        p_out.append(NeuroLifted.of(p_j))
        df_out.append(NeuroLifted.of(df_j))

    return NeuroResult(
        value=DonorCR2OLSReport(
            beta=tuple(betas_out),
            se=tuple(ses_out),
            t_stat=tuple(t_out),
            p_value=tuple(p_out),
            df_satterthwaite=tuple(df_out),
            n_observations=n,
            n_independent_donors=g_count,
            delegated_to_enter_cell=False,
        ),
        flags=(
            NeuroFlag(NeuroFlagCode.CR2_BELL_MCCAFFREY_APPLIED, "Standalone Bell-McCaffrey CR2."),
            NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Computational donor inference."),
        ),
        provenance=prov,
    )


def huber_confounder_residualize(
    y: np.ndarray,
    confounders: np.ndarray,
    *,
    delta: float = 1.345,
    max_iter: int = 50,
    tol: float = 1e-7,
) -> NeuroLifted[np.ndarray]:
    """Residualize y against confounders via Huber IRLS, failing closed if n < 6 or degenerate."""
    y_arr = np.asarray(y, dtype=np.float64)
    c_arr = np.asarray(confounders, dtype=np.float64)
    if c_arr.ndim == 1:
        c_arr = c_arr.reshape(-1, 1)
    if y_arr.ndim != 1 or c_arr.shape[0] != y_arr.size:
        raise ValueError("y must be 1D and confounders must match row count.")
    if y_arr.size < 6:
        return NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_DONORS)
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(c_arr))):
        return NeuroLifted.missing(NeuroMissingReason.NON_FINITE)

    col_stds = np.std(c_arr, axis=0)
    if np.any(col_stds <= 1e-12):
        return NeuroLifted.missing(NeuroMissingReason.CONFOUNDER_DEGENERACY)

    design = np.column_stack([np.ones(y_arr.size, dtype=np.float64), c_arr])
    if int(np.linalg.matrix_rank(design)) < design.shape[1]:
        return NeuroLifted.missing(NeuroMissingReason.CONFOUNDER_DEGENERACY)

    beta, _, _, _ = linalg.lstsq(design, y_arr)
    for _ in range(max_iter):
        resid = y_arr - design @ beta
        med = float(np.median(resid))
        mad_scale = float(np.median(np.abs(resid - med))) / 0.67448975
        if mad_scale <= 1e-12:
            break
        scaled = np.abs(resid) / mad_scale
        weights = np.ones_like(scaled)
        heavy = scaled > delta
        weights[heavy] = delta / scaled[heavy]
        w_sqrt = np.sqrt(weights)
        xw = design * w_sqrt[:, None]
        yw = y_arr * w_sqrt
        beta_next, _, _, _ = linalg.lstsq(xw, yw)
        if float(np.max(np.abs(beta_next - beta))) < tol:
            beta = beta_next
            break
        beta = beta_next

    # Return mean-centered confounder-stripped residuals (excluding intercept shift)
    clean_resid = y_arr - (design @ beta)
    return NeuroLifted.of_value(clean_resid)
