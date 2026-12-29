"""Tests for v0.2.0 multi-block sliding-window tiling and Mondrian split-conformal calibration."""

from __future__ import annotations

import numpy as np

import enter_neuro as en


def test_high_density_and_long_recording_tiling_roundtrip() -> None:
    """Verify >256-channel (300 channels x 512 samples) EEG tiles and stitches cleanly."""
    rng = np.random.default_rng(2026)
    adapter = en.BraintokenAdapter.load("human", force_reference=True)
    grids = np.meshgrid(
        np.linspace(0.0, 2.0 * np.pi, 300, dtype=np.float64),
        np.linspace(0.0, 4.0 * np.pi, 512, dtype=np.float64),
        indexing="ij",
    )
    big_eeg = (30e-6 * np.sin(grids[0]) + 20e-6 * np.cos(grids[1])) + rng.normal(0.0, 1e-6, size=(300, 512))
    big_eeg[10, 20:40] = np.nan

    blocks = en.chunk_and_encode_recording(
        adapter,
        "human/eeg",
        big_eeg,
        fs=256.0,
        max_rows_per_block=128,
        max_samples_per_window=256,
        stride_samples=128,
    )
    if len(blocks) < 6:
        raise AssertionError(f"Expected multi-row x strided-time blocks, got {len(blocks)}.")

    stitched = en.stitch_decoded_chunks(adapter, blocks)
    if stitched.reconstructed.shape != (300, 512):
        raise AssertionError(f"Unexpected stitched shape {stitched.reconstructed.shape}.")
    if not np.all(np.isnan(stitched.reconstructed[10, 20:40])):
        raise AssertionError("Masked NaN segment must remain NaN after stitching.")

    obs = np.isfinite(big_eeg)
    corr = float(np.corrcoef(big_eeg[obs], stitched.reconstructed[obs])[0, 1])
    if corr < 0.85:
        raise AssertionError(f"Expected high stitched correlation, got {corr}.")


def test_mondrian_split_conformal_and_selective_risk_and_logo_cv() -> None:
    rng = np.random.default_rng(5150)
    cal_p = rng.uniform(-1.0, 1.0, size=80)
    cal_g = ["human"] * 40 + ["mouse"] * 40
    cal_y = cal_p + np.where(np.asarray(cal_g) == "human", rng.normal(0, 0.1, 80), rng.normal(0, 0.4, 80))

    ev_p = rng.uniform(-1.0, 1.0, size=60)
    ev_g = ["human"] * 30 + ["mouse"] * 30
    ev_y = ev_p + np.where(np.asarray(ev_g) == "human", rng.normal(0, 0.1, 60), rng.normal(0, 0.4, 60))

    conf = en.mondrian_split_conformal_calibrate(cal_p, cal_y, cal_g, ev_p, ev_y, ev_g, alpha=0.10).value
    if not conf.calibrated_within_tolerance:
        raise AssertionError(f"Mondrian conformal missed target coverage: {conf.to_dict()}")
    if conf.group_quantiles["mouse"] <= conf.group_quantiles["human"]:
        raise AssertionError("Higher-noise mouse group must receive wider Mondrian quantile than human.")

    # Grouped OOF CV & Selective risk
    X = rng.standard_normal((90, 4))
    logits = 1.8 * X[:, 0] - 1.2 * X[:, 1]
    probs_true = 1.0 / (1.0 + np.exp(-logits))
    y_bin = (rng.uniform(0.0, 1.0, size=90) < probs_true).astype(float)
    waves = [f"W{i % 5}" for i in range(90)]

    oof = en.grouped_oof_cv_metrics(X, y_bin, waves).value
    if oof.auroc.unwrap() < 0.75 or oof.brier_score.unwrap() > 0.22:
        raise AssertionError(f"Unexpected grouped OOF CV performance: {oof.to_dict()}")

    sel = en.selective_risk_abstention_curve(probs_true, y_bin).value
    if sel.selective_80_brier.unwrap() >= sel.full_coverage_brier.unwrap():
        raise AssertionError("Selective-80% risk should improve over full-coverage Brier.")
