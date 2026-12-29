"""Multi-window temporal striding and multi-row block tiling for long/high-density recordings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from enter_neuro._version import BAR_INCREMENT
from enter_neuro.adapter import BraintokenAdapter, DecodedWindow, EncodedTokens, PreparedWindow
from enter_neuro.registry import get_modality_spec


@dataclass(frozen=True)
class TiledEncodedBlock:
    """One (row_block, time_window) encoded slice of a long or high-channel recording."""

    entry: str
    row_offset: int
    row_count: int
    total_rows: int
    sample_offset: int
    sample_count: int
    total_samples: int
    window_start_s: float
    window: PreparedWindow
    tokens: EncodedTokens
    bar_increment: int = BAR_INCREMENT

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "entry": self.entry,
            "row_offset": self.row_offset,
            "row_count": self.row_count,
            "total_rows": self.total_rows,
            "sample_offset": self.sample_offset,
            "sample_count": self.sample_count,
            "total_samples": self.total_samples,
            "window_start_s": self.window_start_s,
            "n_tokens": self.tokens.n_tokens,
            "grid": list(self.tokens.grid),
            "checkpoint_sha256": self.tokens.checkpoint_sha256,
            "bar_increment": self.bar_increment,
        }


def chunk_and_encode_recording(
    adapter: BraintokenAdapter,
    entry: str,
    signal: np.ndarray,
    *,
    fs: float,
    max_rows_per_block: int | None = None,
    max_samples_per_window: int | None = None,
    stride_samples: int | None = None,
    channel_names: Sequence[str] | None = None,
    variable: str | None = None,
    unit: str | None = None,
) -> tuple[TiledEncodedBlock, ...]:
    """Tile a 1D/2D `grid_2d` recording across row blocks and strided time intervals.

    Implements the `row_offset` / `total_rows` / `window_start_s` archival protocol
    from `braintoken/docs/usage.md` so >256-channel or multi-hour streams never overflow.
    """
    spec = get_modality_spec(entry)
    if spec.layout != "grid_2d":
        raise ValueError(f"chunk_and_encode_recording supports grid_2d entries, got {entry!r}.")
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be finite and positive.")

    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D recording, got shape {arr.shape}.")

    total_rows, total_samples = arr.shape
    if total_rows == 0 or total_samples == 0:
        raise ValueError("Recording must have positive row and sample counts.")

    row_cap = spec.canvas[0] if max_rows_per_block is None else min(max_rows_per_block, spec.canvas[0])
    time_cap = (
        spec.canvas[1] if max_samples_per_window is None else min(max_samples_per_window, spec.canvas[1])
    )
    if row_cap <= 0 or time_cap <= 0:
        raise ValueError("Block capacities must be positive.")

    step_t = time_cap if stride_samples is None else int(stride_samples)
    if step_t <= 0:
        raise ValueError("stride_samples must be positive.")

    if channel_names is not None:
        if len(channel_names) != total_rows:
            raise ValueError("channel_names length must equal total_rows.")
        all_names = tuple(str(c) for c in channel_names)
    else:
        all_names = tuple(f"ch_{i:04d}" for i in range(total_rows))

    # Build time start offsets covering the full recording
    t_starts: list[int] = list(range(0, total_samples, step_t))
    if len(t_starts) > 1 and (t_starts[-1] + time_cap > total_samples):
        # Keep final partial window anchored at t_starts[-1] (valid up to total_samples)
        pass

    blocks: list[TiledEncodedBlock] = []
    for r0 in range(0, total_rows, row_cap):
        r1 = min(total_rows, r0 + row_cap)
        sub_names = all_names[r0:r1]
        for t0 in t_starts:
            t1 = min(total_samples, t0 + time_cap)
            if t1 <= t0:
                continue
            sub_sig = arr[r0:r1, t0:t1]
            win = adapter.prepare(
                entry,
                sub_sig,
                fs=fs,
                channel_names=sub_names,
                variable=variable,
                unit=unit,
            )
            toks = adapter.encode(win)
            blocks.append(
                TiledEncodedBlock(
                    entry=entry,
                    row_offset=r0,
                    row_count=r1 - r0,
                    total_rows=total_rows,
                    sample_offset=t0,
                    sample_count=t1 - t0,
                    total_samples=total_samples,
                    window_start_s=float(t0 / fs),
                    window=win,
                    tokens=toks,
                )
            )

    return tuple(blocks)


def stitch_decoded_chunks(
    adapter: BraintokenAdapter,
    blocks: Sequence[TiledEncodedBlock],
) -> DecodedWindow:
    """Decode and stitch tiled blocks back into physical units, averaging only observed overlaps."""
    if not blocks:
        raise ValueError("Provide at least one TiledEncodedBlock to stitch.")

    first = blocks[0]
    total_rows = first.total_rows
    total_samples = first.total_samples
    entry = first.entry

    accum = np.zeros((total_rows, total_samples), dtype=np.float64)
    counts = np.zeros((total_rows, total_samples), dtype=np.int32)
    unit = first.window.unit
    is_std = False

    for blk in blocks:
        if blk.entry != entry or blk.total_rows != total_rows or blk.total_samples != total_samples:
            raise ValueError("Inconsistent block geometry in stitch_decoded_chunks.")
        dec = adapter.decode_to_physical(blk.tokens, blk.window)
        is_std = dec.is_standardized_only
        r_slice = slice(blk.row_offset, blk.row_offset + blk.row_count)
        t_slice = slice(blk.sample_offset, blk.sample_offset + blk.sample_count)
        obs = dec.sample_mask
        sub_acc = accum[r_slice, t_slice]
        sub_cnt = counts[r_slice, t_slice]
        sub_acc[obs] = sub_acc[obs] + dec.reconstructed[obs]
        sub_cnt[obs] = sub_cnt[obs] + 1

    global_mask = counts > 0
    full_recon = np.full((total_rows, total_samples), np.nan, dtype=np.float64)
    full_recon[global_mask] = accum[global_mask] / counts[global_mask].astype(np.float64)

    return DecodedWindow(
        entry=entry,
        reconstructed=full_recon,
        sample_mask=global_mask,
        unit=unit,
        is_standardized_only=is_std,
        backend_mode=adapter.backend_mode,
    )
