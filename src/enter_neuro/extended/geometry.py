"""EN-ALG-49..54: Representation Geometry, Subspace Stability, Gluing, Cycles, Transport, Commutators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy import linalg

from enter_neuro._version import BAR_INCREMENT


@dataclass(frozen=True)
class EffectiveRankSpectrumResult:
    """EN-ALG-49 (Math04-A): Five distinct notions of rank kept explicitly separate."""

    algebraic_max_rank: int
    numerical_rank: int
    stable_rank: float
    entropy_effective_rank: float
    participation_ratio_rank: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-49",
            "algebraic_max_rank": self.algebraic_max_rank,
            "numerical_rank": self.numerical_rank,
            "stable_rank": self.stable_rank,
            "entropy_effective_rank": self.entropy_effective_rank,
            "participation_ratio_rank": self.participation_ratio_rank,
            "bar_increment": self.bar_increment,
        }


def effective_rank_spectrum(
    X: np.ndarray,
    *,
    rtol: float = 1e-10,
) -> EffectiveRankSpectrumResult:
    """EN-ALG-49 (Math04-A): Compute algebraic, numerical, stable, entropy, and participation ranks."""
    mat = np.asarray(X, dtype=float)
    if mat.ndim != 2 or min(mat.shape) == 0 or not np.isfinite(mat).all():
        raise ValueError("X must be a finite non-empty 2D matrix")

    svals = linalg.svdvals(mat)
    alg_max = int(min(mat.shape))
    s0 = float(svals[0])
    if s0 <= 0.0:
        return EffectiveRankSpectrumResult(alg_max, 0, 0.0, 0.0, 0.0)

    num_rank = int(np.count_nonzero(svals > rtol * s0))
    sq = svals * svals
    stable = float(np.sum(sq) / (s0 * s0))

    pos_s = svals[svals > 0.0]
    p = pos_s / float(np.sum(pos_s))
    ent_rank = float(math.exp(-float(np.sum(p * np.log(p)))))

    sum_sq = float(np.sum(sq))
    sum_fourth = float(np.sum(sq * sq))
    pr_rank = (sum_sq * sum_sq / sum_fourth) if sum_fourth > 0.0 else 0.0

    return EffectiveRankSpectrumResult(
        algebraic_max_rank=alg_max,
        numerical_rank=num_rank,
        stable_rank=stable,
        entropy_effective_rank=ent_rank,
        participation_ratio_rank=pr_rank,
    )


@dataclass(frozen=True)
class SpectralSubspaceStabilityResult:
    """EN-ALG-50 (Math01-A): Projector spectral distance ||U U^T - V V^T||_2 and eigengap."""

    subspace_dim_k: int
    projector_spectral_distance: float
    principal_angle_max_rad: float
    eigengap_at_k: float | None
    davis_kahan_well_conditioned: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-50",
            "subspace_dim_k": self.subspace_dim_k,
            "projector_spectral_distance": self.projector_spectral_distance,
            "principal_angle_max_rad": self.principal_angle_max_rad,
            "eigengap_at_k": self.eigengap_at_k,
            "davis_kahan_well_conditioned": self.davis_kahan_well_conditioned,
            "bar_increment": self.bar_increment,
        }


def spectral_subspace_stability(
    basis_u: np.ndarray,
    basis_v: np.ndarray,
    *,
    singular_values_ref: np.ndarray | None = None,
) -> SpectralSubspaceStabilityResult:
    """EN-ALG-50 (Math01-A): Orthonormalize U, V and measure ||P_U - P_V||_2."""
    U_raw = np.asarray(basis_u, dtype=float)
    V_raw = np.asarray(basis_v, dtype=float)
    if U_raw.ndim != 2 or U_raw.shape != V_raw.shape or min(U_raw.shape) == 0:
        raise ValueError("basis_u and basis_v must share non-empty 2D shape [D, k]")
    if not (np.isfinite(U_raw).all() and np.isfinite(V_raw).all()):
        raise ValueError("Non-finite basis matrices")

    k = U_raw.shape[1]
    Qu, _ = linalg.qr(U_raw, mode="economic")
    Qv, _ = linalg.qr(V_raw, mode="economic")
    diff = (Qu @ Qu.T) - (Qv @ Qv.T)
    dist = float(linalg.svdvals(diff)[0])
    dist_clamped = max(0.0, min(1.0, dist))
    theta_max = float(math.asin(dist_clamped))

    gap: float | None = None
    well_cond = True
    if singular_values_ref is not None:
        sv = np.sort(np.asarray(singular_values_ref, dtype=float).reshape(-1))[::-1]
        if sv.size > k:
            gap = float(sv[k - 1] - sv[k])
            well_cond = gap > max(1e-6, dist_clamped)

    return SpectralSubspaceStabilityResult(
        subspace_dim_k=k,
        projector_spectral_distance=dist_clamped,
        principal_angle_max_rad=theta_max,
        eigengap_at_k=gap,
        davis_kahan_well_conditioned=well_cond,
    )


@dataclass(frozen=True)
class LocalGlobalGluingResult:
    """EN-ALG-51 (Em09-C + Fibre-Res-A): Overlapping-window disagreement before stitch averaging."""

    status: str
    overlap_disagreement_mse: float | None
    overlap_pair_count: int
    total_overlap_weight: float
    gluing_consistent: bool | None
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-51",
            "status": self.status,
            "overlap_disagreement_mse": self.overlap_disagreement_mse,
            "overlap_pair_count": self.overlap_pair_count,
            "total_overlap_weight": self.total_overlap_weight,
            "gluing_consistent": self.gluing_consistent,
            "bar_increment": self.bar_increment,
        }


def local_global_gluing_audit(
    window_predictions: Sequence[np.ndarray],
    window_intervals: Sequence[tuple[int, int]],
    *,
    disagreement_tolerance: float = 1e-2,
) -> LocalGlobalGluingResult:
    """EN-ALG-51: Audit disagreement across overlapping window intervals; missing overlap != 0."""
    m = len(window_predictions)
    if m < 2 or len(window_intervals) != m:
        raise ValueError("Supply >= 2 window_predictions with matching (start, end) intervals")

    preds: list[np.ndarray] = []
    for p in window_predictions:
        arr = np.asarray(p, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError("Each window prediction must be 1D [T_i] or 2D [C, T_i]")
        preds.append(arr)

    num_sum = 0.0
    den_sum = 0.0
    pair_cnt = 0

    for i in range(m):
        s_i, e_i = int(window_intervals[i][0]), int(window_intervals[i][1])
        if e_i - s_i != preds[i].shape[1]:
            raise ValueError(f"Interval {window_intervals[i]} does not match width {preds[i].shape[1]}")
        for j in range(i + 1, m):
            s_j, e_j = int(window_intervals[j][0]), int(window_intervals[j][1])
            ov_s = max(s_i, s_j)
            ov_e = min(e_i, e_j)
            if ov_e <= ov_s:
                continue
            sub_i = preds[i][:, ov_s - s_i : ov_e - s_i]
            sub_j = preds[j][:, ov_s - s_j : ov_e - s_j]
            valid = np.isfinite(sub_i) & np.isfinite(sub_j)
            w_ij = int(np.count_nonzero(valid))
            if w_ij > 0:
                pair_cnt += 1
                diff = sub_i[valid] - sub_j[valid]
                num_sum += float(np.sum(diff * diff))
                den_sum += float(w_ij)

    if den_sum <= 0.0:
        return LocalGlobalGluingResult(
            status="INSUFFICIENT_EVIDENCE_NO_OVERLAP",
            overlap_disagreement_mse=None,
            overlap_pair_count=0,
            total_overlap_weight=0.0,
            gluing_consistent=None,
        )

    mse = num_sum / den_sum
    return LocalGlobalGluingResult(
        status="EVALUATED",
        overlap_disagreement_mse=mse,
        overlap_pair_count=pair_cnt,
        total_overlap_weight=den_sum,
        gluing_consistent=(mse <= disagreement_tolerance),
    )


def _vr_h1_cycle_lifetimes(points: np.ndarray, max_keep: int = 16, max_landmarks: int = 36) -> np.ndarray:
    """Exact F_2 Vietoris-Rips H_1 persistent homology lifetimes via 2-simplex boundary reduction."""
    pts = points
    if pts.shape[0] > max_landmarks:
        # Deterministic farthest-point landmark subsampling preserving global loop geometry
        chosen = [0]
        min_d = np.linalg.norm(pts - pts[0:1], axis=1)
        for _ in range(max_landmarks - 1):
            nxt = int(np.argmax(min_d))
            chosen.append(nxt)
            min_d = np.minimum(min_d, np.linalg.norm(pts - pts[nxt : nxt + 1], axis=1))
        pts = pts[chosen]

    n = pts.shape[0]
    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)

    # 1. Enumerate and sort 1-simplices (edges) by filtration diameter
    edges: list[tuple[float, int, int]] = []
    for u in range(n):
        for v in range(u + 1, n):
            edges.append((float(dists[u, v]), u, v))
    edges.sort(key=lambda item: (item[0], item[1], item[2]))

    edge_rank: dict[tuple[int, int], int] = {}
    edge_filt = np.empty(len(edges), dtype=float)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    is_positive_h1 = np.zeros(len(edges), dtype=bool)
    for idx, (w, u, v) in enumerate(edges):
        edge_rank[(u, v)] = idx
        edge_filt[idx] = w
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[ru] = rv
        else:
            is_positive_h1[idx] = True

    # 2. Enumerate and sort 2-simplices (triangles) by max edge rank (exact lexicographic filtration)
    triangles: list[tuple[int, int, int, float]] = []
    for u in range(n):
        for v in range(u + 1, n):
            r_uv = edge_rank[(u, v)]
            for w_v in range(v + 1, n):
                r_vw = edge_rank[(v, w_v)]
                r_uw = edge_rank[(u, w_v)]
                e_top = max(r_uv, r_vw, r_uw)
                mask = (1 << r_uv) ^ (1 << r_vw) ^ (1 << r_uw)
                triangles.append((e_top, mask, u * n * n + v * n + w_v, float(edge_filt[e_top])))
    triangles.sort(key=lambda item: (item[0], item[2]))

    # 3. Standard F_2 persistence boundary reduction using Python arbitrary-precision int bitsets
    pivots: dict[int, int] = {}
    paired_death: dict[int, float] = {}
    for _, col_mask, _, tri_diam in triangles:
        cur = col_mask
        while cur != 0:
            low = cur.bit_length() - 1
            if low in pivots:
                cur ^= pivots[low]
            else:
                pivots[low] = cur
                paired_death[low] = tri_diam
                break

    max_diam = float(edge_filt[-1]) if len(edges) > 0 else 0.0
    lifetimes: list[float] = []
    for e_idx in range(len(edges)):
        if not bool(is_positive_h1[e_idx]):
            continue
        birth = float(edge_filt[e_idx])
        death = paired_death[e_idx] if e_idx in paired_death else max_diam
        life = death - birth
        if life > 1e-9:
            lifetimes.append(life)

    if not lifetimes:
        return np.zeros(0, dtype=float)
    arr = np.sort(np.asarray(lifetimes, dtype=float))[::-1]
    return arr[:max_keep]


@dataclass(frozen=True)
class PersistentCycleStabilityResult:
    """EN-ALG-52 (Chrono-NoClock-A): 1D persistent cycle bottleneck stability across views."""

    top_persistence_a: float
    top_persistence_b: float
    bottleneck_lifetime_distance: float
    cycle_geometry_stable: bool
    biological_oscillator_established: bool = False
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-52",
            "top_persistence_a": self.top_persistence_a,
            "top_persistence_b": self.top_persistence_b,
            "bottleneck_lifetime_distance": self.bottleneck_lifetime_distance,
            "cycle_geometry_stable": self.cycle_geometry_stable,
            "biological_oscillator_established": self.biological_oscillator_established,
            "bar_increment": self.bar_increment,
        }


def persistent_cycle_stability(
    trajectory_a: np.ndarray,
    trajectory_b: np.ndarray,
    *,
    stability_tolerance: float = 0.25,
) -> PersistentCycleStabilityResult:
    """EN-ALG-52 (Chrono-NoClock-A): Compare 1D cycle persistence lifetimes across two trajectories."""
    A = np.asarray(trajectory_a, dtype=float)
    B = np.asarray(trajectory_b, dtype=float)
    if A.ndim != 2 or B.ndim != 2 or A.shape[0] < 4 or B.shape[0] < 4:
        raise ValueError("trajectory_a and trajectory_b must be 2D point clouds with >= 4 points")
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        raise ValueError("Non-finite trajectory coordinates")

    la = _vr_h1_cycle_lifetimes(A)
    lb = _vr_h1_cycle_lifetimes(B)
    k = max(la.size, lb.size, 1)
    pa = np.zeros(k, dtype=float)
    pb = np.zeros(k, dtype=float)
    if la.size > 0:
        pa[: la.size] = la
    if lb.size > 0:
        pb[: lb.size] = lb

    # 1D persistence bottleneck distance over sorted lifetimes (matched or matched to diagonal life/2)
    b_dist = float(np.max(np.minimum(np.abs(pa - pb), 0.5 * np.maximum(pa, pb))))

    return PersistentCycleStabilityResult(
        top_persistence_a=float(pa[0]),
        top_persistence_b=float(pb[0]),
        bottleneck_lifetime_distance=b_dist,
        cycle_geometry_stable=(b_dist <= stability_tolerance),
        biological_oscillator_established=False,
    )


@dataclass(frozen=True)
class CrossCheckpointGeometryTransportResult:
    """EN-ALG-53 (Math06-B): Orthogonal Procrustes fitted on dev split, evaluated on held-out split."""

    dev_relative_frobenius_error: float
    heldout_relative_frobenius_error: float
    heldout_r2_transport: float
    orthogonality_defect: float
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-53",
            "dev_relative_frobenius_error": self.dev_relative_frobenius_error,
            "heldout_relative_frobenius_error": self.heldout_relative_frobenius_error,
            "heldout_r2_transport": self.heldout_r2_transport,
            "orthogonality_defect": self.orthogonality_defect,
            "bar_increment": self.bar_increment,
        }


def cross_checkpoint_geometry_transport(
    X_dev: np.ndarray,
    Y_dev: np.ndarray,
    X_eval: np.ndarray,
    Y_eval: np.ndarray,
) -> CrossCheckpointGeometryTransportResult:
    """EN-ALG-53 (Math06-B): Fit R* = U V^T on continuous dev embeddings; score held-out eval split."""
    for name, arr in (("X_dev", X_dev), ("Y_dev", Y_dev), ("X_eval", X_eval), ("Y_eval", Y_eval)):
        raw = np.asarray(arr)
        if np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.bool_):
            raise TypeError(
                f"{name} has discrete integer/bool dtype; map discrete token IDs to continuous embeddings first"
            )

    Xd = np.asarray(X_dev, dtype=float)
    Yd = np.asarray(Y_dev, dtype=float)
    Xe = np.asarray(X_eval, dtype=float)
    Ye = np.asarray(Y_eval, dtype=float)
    if Xd.ndim != 2 or Xd.shape != Yd.shape or Xe.ndim != 2 or Xe.shape != Ye.shape or Xd.shape[1] != Xe.shape[1]:
        raise ValueError("Matched [N, D] dev and eval embedding matrices required")
    if not (np.isfinite(Xd).all() and np.isfinite(Yd).all() and np.isfinite(Xe).all() and np.isfinite(Ye).all()):
        raise ValueError("Non-finite embedding entries")

    mu_x = Xd.mean(axis=0, keepdims=True)
    mu_y = Yd.mean(axis=0, keepdims=True)
    Xdc = Xd - mu_x
    Ydc = Yd - mu_y

    U, _, Vt = linalg.svd(Xdc.T @ Ydc, full_matrices=False)
    R_star = U @ Vt
    orth_def = float(linalg.norm(R_star.T @ R_star - np.eye(R_star.shape[0]), ord="fro"))

    dev_den = max(float(linalg.norm(Ydc, ord="fro")), 1e-12)
    dev_err = float(linalg.norm(Xdc @ R_star - Ydc, ord="fro") / dev_den)

    Xec = Xe - mu_x
    Yec = Ye - mu_y
    eval_den_sq = float(np.sum(Yec * Yec))
    eval_res_sq = float(np.sum((Xec @ R_star - Yec) ** 2))
    eval_err = math.sqrt(eval_res_sq / max(eval_den_sq, 1e-24))
    r2 = max(0.0, 1.0 - (eval_res_sq / max(eval_den_sq, 1e-24)))

    return CrossCheckpointGeometryTransportResult(
        dev_relative_frobenius_error=dev_err,
        heldout_relative_frobenius_error=eval_err,
        heldout_r2_transport=r2,
        orthogonality_defect=orth_def,
    )


@dataclass(frozen=True)
class MultiscaleGeometryCommutatorResult:
    """EN-ALG-54 (Dual-Ledger-Smoothing-Residue-A): ||E(C_s^X(X)) - C_s^Z(E(X))||_F."""

    scale_factor_s: int
    commutator_frobenius_norm: float
    relative_commutator_defect: float
    approximately_commutes: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": "EN-ALG-54",
            "scale_factor_s": self.scale_factor_s,
            "commutator_frobenius_norm": self.commutator_frobenius_norm,
            "relative_commutator_defect": self.relative_commutator_defect,
            "approximately_commutes": self.approximately_commutes,
            "bar_increment": self.bar_increment,
        }


def multiscale_geometry_commutator(
    signal_x: np.ndarray,
    encoder_fn: Callable[[np.ndarray], np.ndarray],
    *,
    scale_factor_s: int = 2,
    commutation_tol: float = 0.10,
) -> MultiscaleGeometryCommutatorResult:
    """EN-ALG-54: Compare encoding after temporal coarse-graining vs coarse-graining after encoding."""
    X = np.asarray(signal_x, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.ndim != 2 or scale_factor_s < 2 or X.shape[1] < 2 * scale_factor_s or not np.isfinite(X).all():
        raise ValueError("signal_x [C, T >= 2*s] must be finite with scale_factor_s >= 2")

    usable_t = (X.shape[1] // scale_factor_s) * scale_factor_s
    X_trim = X[:, :usable_t]

    # C_s^X(X): temporal block-averaging in signal space
    X_coarse = X_trim.reshape(X_trim.shape[0], -1, scale_factor_s).mean(axis=2)
    Z_from_coarse = np.asarray(encoder_fn(X_coarse), dtype=float)

    # E(X) followed by compatible temporal block-averaging C_s^Z in representation space
    Z_fine = np.asarray(encoder_fn(X_trim), dtype=float)
    if Z_fine.ndim == 1:
        Z_fine = Z_fine.reshape(-1, 1)
    if Z_from_coarse.ndim == 1:
        Z_from_coarse = Z_from_coarse.reshape(-1, 1)

    target_blocks = Z_from_coarse.shape[0]
    if Z_fine.shape[0] < target_blocks or Z_fine.shape[1] != Z_from_coarse.shape[1]:
        raise ValueError("encoder_fn must output [N_patches, D] proportional to input temporal length")

    ratio = Z_fine.shape[0] // target_blocks
    Z_trim = Z_fine[: target_blocks * ratio]
    Z_coarse_after = Z_trim.reshape(target_blocks, ratio, Z_fine.shape[1]).mean(axis=1)

    diff = float(linalg.norm(Z_from_coarse - Z_coarse_after, ord="fro"))
    denom = max(
        0.5 * (float(linalg.norm(Z_from_coarse, ord="fro")) + float(linalg.norm(Z_coarse_after, ord="fro"))),
        1e-12,
    )
    rel = diff / denom

    return MultiscaleGeometryCommutatorResult(
        scale_factor_s=scale_factor_s,
        commutator_frobenius_norm=diff,
        relative_commutator_defect=rel,
        approximately_commutes=(rel <= commutation_tol),
    )
