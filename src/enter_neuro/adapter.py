"""BrainToken live PyTorch wrapper and deterministic 8-codebook PQ reference backend."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

import numpy as np

from enter_neuro._compat import HAS_BRAINTOKEN, sha256_array
from enter_neuro._version import BAR_INCREMENT
from enter_neuro.registry import (
    CODE_DIM,
    CODEBOOK_SIZE,
    LATENT_DIM,
    ModalityEntrySpec,
    N_CODEBOOKS,
    get_checkpoint_spec,
    get_modality_spec,
)


class BackendMode(str, Enum):
    LIVE_BRAINTOKEN = "LIVE_BRAINTOKEN"
    DETERMINISTIC_PQ_REFERENCE = "DETERMINISTIC_PQ_REFERENCE"


@dataclass(frozen=True)
class PreparedWindow:
    """Prepared recording window tracking observed sample mask and normalization metadata."""

    entry: str
    checkpoint: str
    signal: np.ndarray
    sample_mask: np.ndarray
    padded_canvas: np.ndarray
    padded_mask: np.ndarray
    fs: float
    original_shape: tuple[int, ...]
    mean_offset: float
    std_scale: float
    channel_names: tuple[str, ...]
    variable_name: str | None = None
    unit: str = ""
    upstream_window: Any = None

    @property
    def observed_count(self) -> int:
        return int(np.count_nonzero(self.sample_mask))

    @property
    def observed_fraction(self) -> float:
        if self.sample_mask.size == 0:
            return 0.0
        return float(np.count_nonzero(self.sample_mask) / self.sample_mask.size)


@dataclass(frozen=True)
class EncodedTokens:
    """Sparse row-major BrainToken representation with [N, 8] int16 codebook indices."""

    entry: str
    checkpoint: str
    ids: np.ndarray
    token_mask: np.ndarray
    grid: tuple[int, ...]
    coordinates: np.ndarray
    prequant: np.ndarray | None
    checkpoint_sha256: str
    backend_mode: BackendMode
    upstream_tokens: Any = None
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        ids_arr = np.asarray(self.ids, dtype=np.int16)
        if ids_arr.ndim != 2 or ids_arr.shape[1] != N_CODEBOOKS:
            raise ValueError(f"EncodedTokens.ids must have shape [N, {N_CODEBOOKS}], got {ids_arr.shape}.")
        if ids_arr.size > 0 and (int(ids_arr.min()) < 0 or int(ids_arr.max()) >= CODEBOOK_SIZE):
            raise ValueError(f"Codebook IDs must lie in [0, {CODEBOOK_SIZE - 1}].")
        mask_arr = np.asarray(self.token_mask, dtype=bool).reshape(-1)
        if int(np.count_nonzero(mask_arr)) != ids_arr.shape[0]:
            raise ValueError(
                f"token_mask active count ({int(np.count_nonzero(mask_arr))}) != n_tokens ({ids_arr.shape[0]})."
            )
        if int(np.prod(self.grid)) != mask_arr.size:
            raise ValueError(f"grid product {int(np.prod(self.grid))} != token_mask length {mask_arr.size}.")
        coords_arr = np.asarray(self.coordinates, dtype=np.int32)
        object.__setattr__(self, "ids", ids_arr)
        object.__setattr__(self, "token_mask", mask_arr)
        object.__setattr__(self, "coordinates", coords_arr)
        if self.prequant is not None:
            pq = np.asarray(self.prequant, dtype=np.float32)
            if pq.shape != (ids_arr.shape[0], LATENT_DIM):
                raise ValueError(f"prequant must have shape ({ids_arr.shape[0]}, {LATENT_DIM}).")
            object.__setattr__(self, "prequant", pq)

    @property
    def n_tokens(self) -> int:
        return int(self.ids.shape[0])

    def dense_ids(self, fill: int = -1) -> np.ndarray:
        """Return [8, *grid] int16 array with `fill` (-1) in unobserved patches."""
        flat = np.full((N_CODEBOOKS, self.token_mask.size), fill, dtype=np.int16)
        if self.n_tokens > 0:
            flat[:, self.token_mask] = self.ids.T
        return flat.reshape((N_CODEBOOKS, *self.grid))


@dataclass(frozen=True)
class DecodedWindow:
    """Physical or standardized reconstruction paired explicitly with observed sample mask."""

    entry: str
    reconstructed: np.ndarray
    sample_mask: np.ndarray
    unit: str
    is_standardized_only: bool
    backend_mode: BackendMode

    def observed_values(self) -> np.ndarray:
        """Extract strictly observed reconstructed samples (excluding zero-filled masked positions)."""
        return self.reconstructed[self.sample_mask]


def _build_reference_codebooks(checkpoint: str) -> tuple[np.ndarray, str]:
    """Generate deterministic L2-normalized [8, 4096, 8] codebooks seeded by checkpoint name."""
    seed_bytes = hashlib.sha256(f"enter-neuro-ref-codebook-v1:{checkpoint}".encode("utf-8")).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "little")
    rng = np.random.default_rng(seed_int)
    raw = rng.standard_normal((N_CODEBOOKS, CODEBOOK_SIZE, CODE_DIM)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    codebooks = raw / np.clip(norms, 1e-8, None)
    digest = sha256_array(codebooks)
    return codebooks, digest


def _build_projection_basis(
    patch_shape: tuple[int, ...], checkpoint: str
) -> tuple[np.ndarray, np.ndarray]:
    """Construct deterministic orthonormal ND low-pass DCT + 64x64 QR projection matrices."""
    from scipy.fft import idctn

    patch_elems = int(np.prod(patch_shape))
    seed_bytes = hashlib.sha256(
        f"enter-neuro-ref-proj-v2:{checkpoint}:{patch_shape}".encode("utf-8")
    ).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "little")
    rng = np.random.default_rng(seed_int)
    q64, _ = np.linalg.qr(rng.standard_normal((LATENT_DIM, LATENT_DIM)).astype(np.float64))

    if patch_elems <= LATENT_DIM:
        q_small, _ = np.linalg.qr(rng.standard_normal((LATENT_DIM, LATENT_DIM)).astype(np.float64))
        analysis = (q_small[:patch_elems, :] * math.sqrt(LATENT_DIM / max(patch_elems, 1))).astype(
            np.float32
        )
        synthesis = np.linalg.pinv(analysis.astype(np.float64)).astype(np.float32)
        return analysis, synthesis

    # Select the 64 lowest multi-dimensional spatial/temporal DCT frequencies
    freq_coords = list(np.ndindex(*patch_shape))
    freq_coords.sort(
        key=lambda idx: sum((idx[d] / float(max(patch_shape[d], 1))) ** 2 for d in range(len(patch_shape)))
    )
    selected = freq_coords[:LATENT_DIM]
    cols: list[np.ndarray] = []
    for f_idx in selected:
        spec_grid = np.zeros(patch_shape, dtype=np.float64)
        spec_grid[f_idx] = 1.0
        spatial_atom = idctn(spec_grid, norm="ortho").reshape(-1)
        cols.append(spatial_atom)
    low_freq = np.column_stack(cols)  # [patch_elems, 64] with exact orthonormal columns (L^T L = I_64)
    analysis = (low_freq @ q64).astype(np.float32)
    synthesis = analysis.T
    return analysis, synthesis


class BraintokenAdapter:
    """Unified adapter running live BAAI BrainToken checkpoints or deterministic PQ reference."""

    def __init__(
        self,
        checkpoint: str,
        *,
        backend_mode: BackendMode,
        live_tokenizer: Any = None,
    ) -> None:
        self.checkpoint_spec = get_checkpoint_spec(checkpoint)
        self.checkpoint = checkpoint
        self.backend_mode = backend_mode
        self._live_tokenizer = live_tokenizer
        self._decoder_dropped = False

        if backend_mode is BackendMode.LIVE_BRAINTOKEN:
            if live_tokenizer is None:
                raise ValueError("LIVE_BRAINTOKEN mode requires an initialized braintoken.Tokenizer.")
            self.checkpoint_sha256 = str(live_tokenizer.sha256)
            self._ref_codebooks: np.ndarray | None = None
        else:
            cbs, digest = _build_reference_codebooks(checkpoint)
            self._ref_codebooks = cbs
            self.checkpoint_sha256 = digest

    @classmethod
    def load(
        cls,
        checkpoint: str,
        *,
        device: str = "cpu",
        revision: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        allow_reference_fallback: bool = False,
        force_reference: bool = False,
    ) -> BraintokenAdapter:
        """Load a BrainToken checkpoint or fall back transparently to DeterministicPQReference."""
        get_checkpoint_spec(checkpoint)
        if force_reference:
            return cls(checkpoint, backend_mode=BackendMode.DETERMINISTIC_PQ_REFERENCE)

        if HAS_BRAINTOKEN:
            import braintoken as bt

            try:
                kwargs: dict[str, Any] = {
                    "device": device,
                    "local_files_only": local_files_only,
                }
                if revision is not None:
                    kwargs["revision"] = revision
                if cache_dir is not None:
                    kwargs["cache_dir"] = cache_dir
                tok = bt.load(checkpoint, **kwargs)
                return cls(
                    checkpoint,
                    backend_mode=BackendMode.LIVE_BRAINTOKEN,
                    live_tokenizer=tok,
                )
            except (OSError, RuntimeError, ValueError):
                if not allow_reference_fallback:
                    raise
                return cls(checkpoint, backend_mode=BackendMode.DETERMINISTIC_PQ_REFERENCE)

        if allow_reference_fallback:
            return cls(checkpoint, backend_mode=BackendMode.DETERMINISTIC_PQ_REFERENCE)
        raise ImportError(
            "Live `braintoken` package is not installed. Install `enter-neuro[braintoken]` "
            "or pass `allow_reference_fallback=True` for deterministic PQ reference mode."
        )

    @property
    def decoder_available(self) -> bool:
        return not self._decoder_dropped

    def drop_decoder(self) -> None:
        """Release the 24-layer decoder weights (~53% of FP32 RAM/VRAM) after initial R^2 gating."""
        self._decoder_dropped = True
        if self._live_tokenizer is not None and hasattr(self._live_tokenizer, "model"):
            model = self._live_tokenizer.model
            if hasattr(model, "decoder"):
                model.decoder = None

    def codebooks(self) -> np.ndarray:
        """Return normalized [8, 4096, 8] float32 codebooks."""
        if self.backend_mode is BackendMode.LIVE_BRAINTOKEN:
            cb = self._live_tokenizer.codebooks().detach().cpu().numpy().astype(np.float32)
            return cb
        if self._ref_codebooks is None:
            raise RuntimeError("Reference codebooks unexpectedly missing.")
        return self._ref_codebooks.copy()

    def codebook_vectors(self, ids: np.ndarray) -> np.ndarray:
        """Look up [N, 64] quantized latent vectors from [N, 8] codebook indices."""
        ids_arr = np.asarray(ids, dtype=np.int64)
        if ids_arr.ndim != 2 or ids_arr.shape[1] != N_CODEBOOKS:
            raise ValueError(f"ids must have shape [N, {N_CODEBOOKS}].")
        if self.backend_mode is BackendMode.LIVE_BRAINTOKEN:
            import torch

            t_ids = torch.as_tensor(ids_arr, dtype=torch.long, device=self._live_tokenizer.device)
            vecs = self._live_tokenizer.codebook_vectors(t_ids)
            return vecs.detach().cpu().numpy().astype(np.float32)
        cbs = self.codebooks()
        parts = [cbs[c, ids_arr[:, c], :] for c in range(N_CODEBOOKS)]
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def prepare(
        self,
        entry: str,
        signal: np.ndarray,
        *,
        fs: float,
        channel_names: Sequence[str] | None = None,
        variable: str | None = None,
        unit: str | None = None,
    ) -> PreparedWindow:
        """Validate geometry, track finite sample mask, and prepare recording for tokenization."""
        spec = get_modality_spec(entry)
        if spec.checkpoint != self.checkpoint:
            raise ValueError(
                f"Entry {entry!r} belongs to checkpoint {spec.checkpoint!r}, not {self.checkpoint!r}."
            )
        if spec.supports_to_physical and (not math.isfinite(fs) or fs <= 0.0):
            raise ValueError(f"Sampling rate fs must be finite and positive, got {fs!r}.")

        arr = np.asarray(signal, dtype=np.float64)
        if spec.layout == "grid_2d":
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim != 2:
                raise ValueError(f"{entry} expects 1D or 2D [rows, samples] array, got shape {arr.shape}.")
            if arr.shape[0] > spec.canvas[0] or arr.shape[1] > spec.canvas[1]:
                raise ValueError(
                    f"{entry} input shape {arr.shape} exceeds single-window capacity {spec.canvas}."
                )
        elif spec.layout == "volume_4d":
            if arr.ndim == 3:
                arr = arr.reshape(1, *arr.shape)
            if arr.ndim != 4:
                raise ValueError(f"{entry} expects 3D or 4D [frames, x, y, z] array, got {arr.shape}.")
            if any(a > c for a, c in zip(arr.shape, spec.canvas)):
                raise ValueError(
                    f"{entry} volume shape {arr.shape} exceeds capacity {spec.canvas}."
                )

        sample_mask = np.isfinite(arr)
        obs_vals = arr[sample_mask]
        if obs_vals.size == 0:
            mean_offset = 0.0
            std_scale = 1.0
        else:
            mean_offset = float(np.mean(obs_vals))
            raw_std = float(np.std(obs_vals))
            std_scale = raw_std if raw_std > 1e-12 else 1.0

        # Pad to exact patch-multiple sub-canvas within spec.canvas
        padded_shape = tuple(
            min(spec.canvas[i], int(math.ceil(max(arr.shape[i], 1) / spec.patch[i]) * spec.patch[i]))
            for i in range(arr.ndim)
        )
        padded_canvas = np.zeros(padded_shape, dtype=np.float32)
        padded_mask = np.zeros(padded_shape, dtype=bool)

        slices = tuple(slice(0, arr.shape[i]) for i in range(arr.ndim))
        normed = np.zeros_like(arr, dtype=np.float32)
        normed[sample_mask] = ((arr[sample_mask] - mean_offset) / std_scale).astype(np.float32)
        padded_canvas[slices] = normed
        padded_mask[slices] = sample_mask

        resolved_unit = unit if unit is not None else spec.default_unit
        if channel_names is not None:
            ch_tuple = tuple(str(c) for c in channel_names)
        else:
            ch_tuple = tuple(f"ch_{i:03d}" for i in range(arr.shape[0]))

        upstream_win = None
        if self.backend_mode is BackendMode.LIVE_BRAINTOKEN:
            prep_kwargs: dict[str, Any] = {"fs": fs}
            if spec.layout == "grid_2d":
                prep_kwargs["n_time"] = arr.shape[-1]
            if entry == "behavior/continuous":
                prep_kwargs["variable"] = variable if variable is not None else "running_speed"
                prep_kwargs["unit"] = resolved_unit
                raw_in = arr.reshape(-1) if arr.shape[0] == 1 else arr
            else:
                raw_in = arr
                if channel_names is not None and spec.layout == "grid_2d":
                    prep_kwargs["channel_names"] = list(ch_tuple)
            [upstream_win] = self._live_tokenizer.prepare(entry, raw_in, **prep_kwargs)

        return PreparedWindow(
            entry=entry,
            checkpoint=self.checkpoint,
            signal=arr,
            sample_mask=sample_mask,
            padded_canvas=padded_canvas,
            padded_mask=padded_mask,
            fs=float(fs),
            original_shape=tuple(arr.shape),
            mean_offset=mean_offset,
            std_scale=std_scale,
            channel_names=ch_tuple,
            variable_name=variable,
            unit=resolved_unit,
            upstream_window=upstream_win,
        )

    def encode(self, window: PreparedWindow) -> EncodedTokens:
        """Tokenize a PreparedWindow into [N, 8] discrete codebook indices and [N, 64] prequant vectors."""
        spec = get_modality_spec(window.entry)
        if window.checkpoint != self.checkpoint:
            raise ValueError(f"Window checkpoint {window.checkpoint!r} != adapter {self.checkpoint!r}.")

        if self.backend_mode is BackendMode.LIVE_BRAINTOKEN and window.upstream_window is not None:
            [enc] = self._live_tokenizer.encode(window.upstream_window)
            pq = enc.prequant.detach().cpu().numpy().astype(np.float32) if enc.prequant is not None else None
            return EncodedTokens(
                entry=window.entry,
                checkpoint=self.checkpoint,
                ids=enc.ids.detach().cpu().numpy().astype(np.int16),
                token_mask=enc.token_mask.detach().cpu().numpy().astype(bool),
                grid=tuple(int(g) for g in enc.grid),
                coordinates=enc.coordinates.detach().cpu().numpy().astype(np.int32),
                prequant=pq,
                checkpoint_sha256=str(enc.checkpoint_sha256),
                backend_mode=BackendMode.LIVE_BRAINTOKEN,
                upstream_tokens=enc,
            )

        # Deterministic 8-codebook PQ reference path
        grid = tuple(window.padded_canvas.shape[i] // spec.patch[i] for i in range(len(spec.patch)))
        analysis, _ = _build_projection_basis(spec.patch, self.checkpoint)
        cbs = self.codebooks()

        coords_all = list(np.ndindex(*grid))
        token_mask = np.zeros(len(coords_all), dtype=bool)
        observed_patches: list[np.ndarray] = []
        observed_coords: list[tuple[int, ...]] = []

        for flat_idx, g_coord in enumerate(coords_all):
            patch_slices = tuple(
                slice(g_coord[d] * spec.patch[d], (g_coord[d] + 1) * spec.patch[d])
                for d in range(len(spec.patch))
            )
            m_patch = window.padded_mask[patch_slices]
            if np.any(m_patch):
                token_mask[flat_idx] = True
                v_patch = window.padded_canvas[patch_slices].reshape(-1)
                observed_patches.append(v_patch)
                observed_coords.append(g_coord)

        if not observed_patches:
            return EncodedTokens(
                entry=window.entry,
                checkpoint=self.checkpoint,
                ids=np.zeros((0, N_CODEBOOKS), dtype=np.int16),
                token_mask=token_mask,
                grid=grid,
                coordinates=np.zeros((0, len(spec.patch)), dtype=np.int32),
                prequant=np.zeros((0, LATENT_DIM), dtype=np.float32),
                checkpoint_sha256=self.checkpoint_sha256,
                backend_mode=BackendMode.DETERMINISTIC_PQ_REFERENCE,
            )

        patch_mat = np.stack(observed_patches, axis=0).astype(np.float32)  # [N, P]
        prequant = patch_mat @ analysis  # [N, 64]

        ids = np.zeros((prequant.shape[0], N_CODEBOOKS), dtype=np.int16)
        for c in range(N_CODEBOOKS):
            sub = prequant[:, c * CODE_DIM : (c + 1) * CODE_DIM]  # [N, 8]
            # Scale-preserving spherical/cosine quantization across 4,096 entries
            sub_norms = np.linalg.norm(sub, axis=-1, keepdims=True)
            sub_unit = sub / np.clip(sub_norms, 1e-8, None)
            sims = sub_unit @ cbs[c].T  # [N, 4096]
            ids[:, c] = np.argmax(sims, axis=-1).astype(np.int16)

        return EncodedTokens(
            entry=window.entry,
            checkpoint=self.checkpoint,
            ids=ids,
            token_mask=token_mask,
            grid=grid,
            coordinates=np.asarray(observed_coords, dtype=np.int32),
            prequant=prequant,
            checkpoint_sha256=self.checkpoint_sha256,
            backend_mode=BackendMode.DETERMINISTIC_PQ_REFERENCE,
        )

    def decode_to_physical(
        self,
        tokens: EncodedTokens,
        window: PreparedWindow,
        *,
        tiled: bool = True,
    ) -> DecodedWindow:
        """Reconstruct waveform in physical units (or standardized BOLD for fMRI), preserving sample_mask."""
        if self._decoder_dropped:
            raise RuntimeError("Decoder was explicitly dropped via drop_decoder(); reload adapter to decode.")
        spec = get_modality_spec(tokens.entry)

        if (
            self.backend_mode is BackendMode.LIVE_BRAINTOKEN
            and tokens.upstream_tokens is not None
            and window.upstream_window is not None
        ):
            [normed] = self._live_tokenizer.decode(
                tokens.upstream_tokens, masks=window.upstream_window, tiled=tiled
            )
            if spec.supports_to_physical:
                phys = window.upstream_window.to_physical(normed)
                arr = np.asarray(phys, dtype=np.float64)
            else:
                arr = np.asarray(normed.detach().cpu().numpy(), dtype=np.float64)
            # Slice back to original shape
            if arr.ndim > len(window.original_shape):
                arr = arr[0]
            orig_slices = tuple(slice(0, s) for s in window.original_shape)
            cropped = arr[orig_slices].reshape(window.original_shape).copy()
            # Mask unobserved entries with NaN rather than leaving BrainToken's 0.0 fill
            cropped[~window.sample_mask] = np.nan
            return DecodedWindow(
                entry=tokens.entry,
                reconstructed=cropped,
                sample_mask=window.sample_mask.copy(),
                unit=window.unit,
                is_standardized_only=not spec.supports_to_physical,
                backend_mode=BackendMode.LIVE_BRAINTOKEN,
            )

        # Deterministic PQ reference reconstruction from discrete codebook vectors
        patch_elems = int(np.prod(spec.patch))
        _, synthesis = _build_projection_basis(spec.patch, self.checkpoint)
        quant_vecs = self.codebook_vectors(tokens.ids)  # [N, 64]

        # Restore per-subspace amplitude scale from window normalization (or prequant norm profile)
        if tokens.prequant is not None and tokens.n_tokens > 0:
            sub_scales = np.zeros((tokens.n_tokens, N_CODEBOOKS), dtype=np.float32)
            for c in range(N_CODEBOOKS):
                sub_scales[:, c] = np.linalg.norm(
                    tokens.prequant[:, c * CODE_DIM : (c + 1) * CODE_DIM], axis=-1
                )
            scaled_vecs = np.zeros_like(quant_vecs)
            for c in range(N_CODEBOOKS):
                scaled_vecs[:, c * CODE_DIM : (c + 1) * CODE_DIM] = (
                    quant_vecs[:, c * CODE_DIM : (c + 1) * CODE_DIM] * sub_scales[:, c : c + 1]
                )
            latent_for_decode = scaled_vecs
        else:
            latent_for_decode = quant_vecs * math.sqrt(patch_elems / N_CODEBOOKS)

        recon_patches = latent_for_decode @ synthesis  # [N, patch_elems]
        recon_canvas = np.zeros_like(window.padded_canvas, dtype=np.float64)

        coords_all = list(np.ndindex(*tokens.grid))
        obs_cursor = 0
        for flat_idx, g_coord in enumerate(coords_all):
            if tokens.token_mask[flat_idx]:
                patch_slices = tuple(
                    slice(g_coord[d] * spec.patch[d], (g_coord[d] + 1) * spec.patch[d])
                    for d in range(len(spec.patch))
                )
                recon_canvas[patch_slices] = recon_patches[obs_cursor].reshape(spec.patch)
                obs_cursor += 1

        orig_slices = tuple(slice(0, s) for s in window.original_shape)
        cropped = recon_canvas[orig_slices].copy()
        if spec.supports_to_physical:
            cropped = cropped * window.std_scale + window.mean_offset
        cropped[~window.sample_mask] = np.nan

        return DecodedWindow(
            entry=tokens.entry,
            reconstructed=cropped,
            sample_mask=window.sample_mask.copy(),
            unit=window.unit,
            is_standardized_only=not spec.supports_to_physical,
            backend_mode=BackendMode.DETERMINISTIC_PQ_REFERENCE,
        )

    def from_ids(
        self,
        entry: str,
        ids: np.ndarray,
        token_mask: np.ndarray,
        *,
        grid: tuple[int, ...],
        checkpoint_sha256: str,
    ) -> EncodedTokens:
        """Restore EncodedTokens from archived int16 IDs without source waveform (verifying SHA-256)."""
        spec = get_modality_spec(entry)
        if spec.checkpoint != self.checkpoint:
            raise ValueError(f"Entry {entry!r} does not match adapter checkpoint {self.checkpoint!r}.")
        if checkpoint_sha256 != self.checkpoint_sha256:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch: archive has {checkpoint_sha256}, adapter has {self.checkpoint_sha256}."
            )
        mask_arr = np.asarray(token_mask, dtype=bool).reshape(-1)
        coords_all = np.asarray(list(np.ndindex(*grid)), dtype=np.int32)
        obs_coords = coords_all[mask_arr]
        upstream_restored = None
        if self.backend_mode is BackendMode.LIVE_BRAINTOKEN:
            upstream_restored = self._live_tokenizer.from_ids(
                entry,
                np.asarray(ids, dtype=np.int16),
                mask_arr,
                checkpoint_sha256=checkpoint_sha256,
            )
        return EncodedTokens(
            entry=entry,
            checkpoint=self.checkpoint,
            ids=np.asarray(ids, dtype=np.int16),
            token_mask=mask_arr,
            grid=grid,
            coordinates=obs_coords,
            prequant=None,
            checkpoint_sha256=checkpoint_sha256,
            backend_mode=self.backend_mode,
            upstream_tokens=upstream_restored,
        )
