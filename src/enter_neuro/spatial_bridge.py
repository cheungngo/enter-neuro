"""3D fMRI voxel-token parcellation and Moran spectral randomization transcriptomic bridge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg, stats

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
from enter_neuro.adapter import BraintokenAdapter, EncodedTokens
from enter_neuro.registry import CODEBOOK_SIZE, N_CODEBOOKS, get_modality_spec


@dataclass(frozen=True)
class ParcelTokenProfile:
    parcel_id: int
    n_tokens: int
    mean_codebook_entropy: NeuroLifted[float]
    latent_centroid_64d: tuple[float, ...] | None


@dataclass(frozen=True)
class SpatialTranscriptomicCouplingReport:
    n_regions: int
    spearman_rho: NeuroLifted[float]
    pearson_r: NeuroLifted[float]
    moran_empirical_p_spearman: NeuroLifted[float]
    moran_empirical_p_pearson: NeuroLifted[float]
    moran_i_token: NeuroLifted[float]
    moran_i_transcript: NeuroLifted[float]
    n_permutations: int
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_regions": self.n_regions,
            "spearman_rho": self.spearman_rho.to_serializable(),
            "pearson_r": self.pearson_r.to_serializable(),
            "moran_empirical_p_spearman": self.moran_empirical_p_spearman.to_serializable(),
            "moran_empirical_p_pearson": self.moran_empirical_p_pearson.to_serializable(),
            "moran_i_token": self.moran_i_token.to_serializable(),
            "moran_i_transcript": self.moran_i_transcript.to_serializable(),
            "n_permutations": self.n_permutations,
            "bar_increment": self.bar_increment,
        }


def parcellate_fmri_tokens(
    tokens: EncodedTokens,
    parcel_grid_3d: np.ndarray,
    *,
    adapter: BraintokenAdapter | None = None,
) -> dict[int, ParcelTokenProfile]:
    """Aggregate 4D fMRI token patches (`[frames, x, y, z]` patch coords) onto a 3D parcel grid.

    `parcel_grid_3d` has shape matching the spatial token grid `(gx, gy, gz)` with
    integer parcel IDs (> 0 for brain ROIs, <= 0 for background).
    """
    spec = get_modality_spec(tokens.entry)
    if spec.layout != "volume_4d":
        raise ValueError(f"parcellate_fmri_tokens expects a volume_4d entry, got {tokens.entry!r}.")
    if len(tokens.grid) != 4:
        raise ValueError(f"Expected 4D token grid (gt, gx, gy, gz), got {tokens.grid}.")

    spatial_grid = tokens.grid[1:]
    p_grid = np.asarray(parcel_grid_3d, dtype=np.int32)
    if p_grid.shape != spatial_grid:
        raise ValueError(
            f"parcel_grid_3d shape {p_grid.shape} does not match spatial token grid {spatial_grid}."
        )

    latents: np.ndarray | None = None
    if tokens.prequant is not None:
        latents = tokens.prequant.astype(np.float64)
    elif adapter is not None and tokens.n_tokens > 0:
        latents = adapter.codebook_vectors(tokens.ids).astype(np.float64)

    parcel_token_indices: dict[int, list[int]] = {}
    for tok_idx in range(tokens.n_tokens):
        coord = tokens.coordinates[tok_idx]
        pid = int(p_grid[int(coord[1]), int(coord[2]), int(coord[3])])
        if pid > 0:
            if pid not in parcel_token_indices:
                parcel_token_indices[pid] = []
            parcel_token_indices[pid].append(tok_idx)

    unique_pids = sorted(int(x) for x in np.unique(p_grid) if int(x) > 0)
    profiles: dict[int, ParcelTokenProfile] = {}
    log2_k = float(np.log2(CODEBOOK_SIZE))

    for pid in unique_pids:
        if pid not in parcel_token_indices or len(parcel_token_indices[pid]) == 0:
            profiles[pid] = ParcelTokenProfile(
                parcel_id=pid,
                n_tokens=0,
                mean_codebook_entropy=NeuroLifted.missing(NeuroMissingReason.EMPTY_TOKEN_SEQUENCE),
                latent_centroid_64d=None,
            )
            continue

        idx_arr = np.asarray(parcel_token_indices[pid], dtype=np.int64)
        sub_ids = tokens.ids[idx_arr]
        ents: list[float] = []
        for c in range(N_CODEBOOKS):
            _, counts = np.unique(sub_ids[:, c], return_counts=True)
            probs = counts.astype(np.float64) / float(sub_ids.shape[0])
            ents.append(-float(np.sum(probs * np.log2(probs))) / log2_k)
        mean_h = NeuroLifted.of(float(np.mean(ents)))
        centroid = (
            tuple(float(v) for v in np.mean(latents[idx_arr], axis=0))
            if latents is not None
            else None
        )
        profiles[pid] = ParcelTokenProfile(
            parcel_id=pid,
            n_tokens=int(idx_arr.size),
            mean_codebook_entropy=mean_h,
            latent_centroid_64d=centroid,
        )

    return profiles


def _moran_i(values: np.ndarray, W: np.ndarray) -> float:
    z = values - float(np.mean(values))
    denom = float(np.sum(z * z))
    w_sum = float(np.sum(W))
    if denom <= 1e-18 or w_sum <= 1e-18:
        return 0.0
    num = float(z @ W @ z)
    return float((values.size / w_sum) * (num / denom))


def _moran_spectral_surrogates(
    values: np.ndarray,
    W: np.ndarray,
    *,
    n_surrogates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate spatial-autocorrelation-preserving surrogates via Moran Eigenvector Maps (MSR)."""
    n = values.size
    H = np.eye(n) - np.ones((n, n), dtype=np.float64) / float(n)
    sym_w = 0.5 * (W + W.T)
    B = H @ sym_w @ H
    _, eigvecs = linalg.eigh(B)

    z = values - float(np.mean(values))
    sd = float(np.std(values))
    if sd <= 1e-15:
        return np.tile(values, (n_surrogates, 1))
    coeffs = eigvecs.T @ z  # [n]
    amps = np.abs(coeffs)

    # Randomize eigenvector signs (preserving exact squared projection spectrum -> Moran's I)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_surrogates, n))
    # Zero out the constant-mode projection (where amplitude is ~0)
    sur = (signs * amps[None, :]) @ eigvecs.T  # [B, n]
    sur_means = np.mean(sur, axis=1, keepdims=True)
    sur_stds = np.clip(np.std(sur, axis=1, keepdims=True), 1e-12, None)
    return float(np.mean(values)) + ((sur - sur_means) / sur_stds) * sd


def spatial_transcriptomic_token_coupling(
    region_token_scores: np.ndarray,
    region_gene_scores: np.ndarray,
    region_coords_3d: np.ndarray,
    *,
    kernel_length_mm: float = 25.0,
    n_permutations: int = 500,
    rng_seed: int = 20261229,
    claim_id: str = "NEURO-SPATIAL-TRANSCRIPTOMIC-COUPLING",
) -> NeuroResult[SpatialTranscriptomicCouplingReport]:
    """Test cortical parcellation coupling between BrainToken features and regional gene modules.

    Calibrates p-values against Moran spectral randomization (MSR) spatial surrogates
    so smooth anterior-posterior or cortical hierarchy gradients do not inflate Type-I error.
    """
    tok = np.asarray(region_token_scores, dtype=np.float64).reshape(-1)
    gen = np.asarray(region_gene_scores, dtype=np.float64).reshape(-1)
    coords = np.asarray(region_coords_3d, dtype=np.float64)
    if tok.size != gen.size or coords.ndim != 2 or coords.shape != (tok.size, 3):
        raise ValueError("region_token_scores, region_gene_scores, and [R, 3] region_coords_3d must align.")
    if kernel_length_mm <= 0.0:
        raise ValueError("kernel_length_mm must be positive.")

    n_reg = tok.size
    prov = NeuroProvenance(
        function="enter_neuro.spatial_bridge.spatial_transcriptomic_token_coupling",
        claim_id=claim_id,
        params={
            "n_regions": n_reg,
            "kernel_length_mm": kernel_length_mm,
            "n_permutations": n_permutations,
        },
        input_digests={
            "token_scores": sha256_array(tok),
            "gene_scores": sha256_array(gen),
            "coords": sha256_array(coords),
        },
        backend_mode="MORAN_SPECTRAL_RANDOMIZATION",
    )

    if n_reg < 8:
        miss = NeuroLifted.missing(NeuroMissingReason.INSUFFICIENT_REGIONS)
        return NeuroResult(
            value=SpatialTranscriptomicCouplingReport(
                n_reg, miss, miss, miss, miss, miss, miss, n_permutations
            ),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Requires >= 8 brain parcels."),),
            provenance=prov,
        )

    if not (np.all(np.isfinite(tok)) and np.all(np.isfinite(gen)) and np.all(np.isfinite(coords))):
        miss = NeuroLifted.missing(NeuroMissingReason.NON_FINITE)
        return NeuroResult(
            value=SpatialTranscriptomicCouplingReport(
                n_reg, miss, miss, miss, miss, miss, miss, n_permutations
            ),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Non-finite regional scores/coords."),),
            provenance=prov,
        )

    if float(np.std(tok)) <= 1e-15 or float(np.std(gen)) <= 1e-15:
        miss = NeuroLifted.missing(NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL)
        return NeuroResult(
            value=SpatialTranscriptomicCouplingReport(
                n_reg, miss, miss, miss, miss, miss, miss, n_permutations
            ),
            flags=(NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Constant regional profile."),),
            provenance=prov,
        )

    dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    W = np.exp(-dists / kernel_length_mm)
    np.fill_diagonal(W, 0.0)

    obs_pearson = float(stats.pearsonr(tok, gen).statistic)
    obs_spearman = float(stats.spearmanr(tok, gen).statistic)
    mi_tok = _moran_i(tok, W)
    mi_gen = _moran_i(gen, W)

    rng = np.random.default_rng(rng_seed)
    surrogates = _moran_spectral_surrogates(tok, W, n_surrogates=n_permutations, rng=rng)

    ge_pear = 0
    ge_spear = 0
    gen_centered = gen - float(np.mean(gen))
    gen_norm = float(np.linalg.norm(gen_centered))
    gen_ranks = stats.rankdata(gen) - 0.5 * (n_reg + 1)
    gen_rank_norm = float(np.linalg.norm(gen_ranks))

    for b in range(n_permutations):
        s_vec = surrogates[b]
        sc = s_vec - float(np.mean(s_vec))
        sn = float(np.linalg.norm(sc))
        r_b = float(np.dot(sc, gen_centered) / (sn * gen_norm)) if sn > 1e-15 else 0.0
        if abs(r_b) >= abs(obs_pearson) - 1e-12:
            ge_pear += 1

        sr = stats.rankdata(s_vec) - 0.5 * (n_reg + 1)
        srn = float(np.linalg.norm(sr))
        rho_b = float(np.dot(sr, gen_ranks) / (srn * gen_rank_norm)) if srn > 1e-15 else 0.0
        if abs(rho_b) >= abs(obs_spearman) - 1e-12:
            ge_spear += 1

    p_pear = float((1 + ge_pear) / (1 + n_permutations))
    p_spear = float((1 + ge_spear) / (1 + n_permutations))

    return NeuroResult(
        value=SpatialTranscriptomicCouplingReport(
            n_regions=n_reg,
            spearman_rho=NeuroLifted.of(obs_spearman),
            pearson_r=NeuroLifted.of(obs_pearson),
            moran_empirical_p_spearman=NeuroLifted.of(p_spear),
            moran_empirical_p_pearson=NeuroLifted.of(p_pear),
            moran_i_token=NeuroLifted.of(mi_tok),
            moran_i_transcript=NeuroLifted.of(mi_gen),
            n_permutations=n_permutations,
        ),
        flags=(
            NeuroFlag(NeuroFlagCode.PERMUTATION_CALIBRATED, f"Moran spectral randomization B={n_permutations}."),
            NeuroFlag(NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "Cortical parcellation coupling."),
        ),
        provenance=prov,
    )
