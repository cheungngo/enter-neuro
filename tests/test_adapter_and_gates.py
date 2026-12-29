"""Tests for all 16 BrainToken entries, reference PQ round-trips, and mask-aware R^2 gates."""

from __future__ import annotations

import numpy as np
import pytest

import enter_neuro as en


def test_all_16_modality_entries_registered() -> None:
    if len(en.MODALITY_ENTRIES) != 16:
        raise AssertionError(f"Expected 16 BrainToken entries, got {len(en.MODALITY_ENTRIES)}.")
    if set(en.CHECKPOINTS) != {"human", "monkey", "mouse", "behavior"}:
        raise AssertionError("Unexpected checkpoints tuple.")

    # Verify only `behavior` shares weights across species
    for ckpt, spec in en.CHECKPOINT_SPECS.items():
        if ckpt == "behavior" and not spec.shared_across_species:
            raise AssertionError("behavior checkpoint must be marked shared_across_species=True.")
        if ckpt != "behavior" and spec.shared_across_species:
            raise AssertionError(f"{ckpt} neural checkpoint must not claim shared_across_species.")


@pytest.mark.parametrize(
    ("ckpt", "entry", "shape", "fs"),
    [
        ("human", "human/eeg", (16, 64), 256.0),
        ("human", "human/ieeg", (8, 64), 512.0),
        ("human", "human/meg", (16, 32), 600.0),
        ("human", "human/fnirs", (8, 32), 8.0),
        ("human", "human/fmri_dynamic", (2, 16, 16, 16), 0.5),
        ("human", "human/fmri_static", (1, 16, 16, 16), 0.0),
        ("monkey", "monkey/spike", (16, 20), 20.0),
        ("monkey", "monkey/calcium", (16, 10), 10.0),
        ("mouse", "mouse/eeg", (1, 128), 256.0),
        ("mouse", "mouse/spike", (16, 16), 20.0),
        ("mouse", "mouse/calcium", (24, 12), 15.0),
        ("behavior", "behavior/continuous", (1, 128), 30.0),
    ],
)
def test_encode_decode_across_modalities(
    ckpt: str, entry: str, shape: tuple[int, ...], fs: float
) -> None:
    rng = np.random.default_rng(42)
    adapter = en.BraintokenAdapter.load(ckpt, force_reference=True)
    grids = np.meshgrid(
        *[np.linspace(0.0, 2.0 * np.pi, s, dtype=np.float64) for s in shape], indexing="ij"
    )
    sig = sum(np.sin(g) + 0.25 * np.cos(2.0 * g) for g in grids) + rng.normal(0.0, 0.03, size=shape)

    win = adapter.prepare(entry, sig, fs=fs)
    toks = adapter.encode(win)
    if toks.ids.shape[1] != 8 or toks.ids.dtype != np.int16:
        raise AssertionError("Token IDs must be int16 [N, 8].")
    if toks.n_tokens <= 0:
        raise AssertionError("Expected positive token count.")
    dense = toks.dense_ids()
    if dense.shape != (8, *toks.grid):
        raise AssertionError(f"Unexpected dense_ids shape {dense.shape}.")

    dec = adapter.decode_to_physical(toks, win)
    gate = en.audit_reconstruction_fidelity(win, dec, min_r2=0.70, min_pearson_r=0.80)
    if gate.value.status is not en.GateVerdict.PASS:
        raise AssertionError(f"Expected PASS for {entry}, got {gate.value.to_dict()}.")


def test_masked_nan_positions_excluded_from_reconstruction_gate() -> None:
    adapter = en.BraintokenAdapter.load("human", force_reference=True)
    t = np.linspace(0.0, 6.0 * np.pi, 8 * 64, dtype=np.float64)
    sig = (100e-6 + 35e-6 * np.sin(t)).reshape(8, 64)
    # Mask half of row 0 and an entire 8x8 patch with NaN
    sig[0, :32] = np.nan
    sig[:8, 56:64] = np.nan

    win = adapter.prepare("human/eeg", sig, fs=256.0)
    toks = adapter.encode(win)
    # Wholly missing 8x8 patch must drop out of sparse token sequence
    if toks.n_tokens != 7:
        raise AssertionError(f"Expected 7 observed patches out of 8, got {toks.n_tokens}.")

    dec = adapter.decode_to_physical(toks, win)
    if not np.all(np.isnan(dec.reconstructed[~win.sample_mask])):
        raise AssertionError("Unobserved sample_mask slots must be NaN, never zero-filled 0.0.")

    gate = en.audit_reconstruction_fidelity(win, dec, min_r2=0.65, min_pearson_r=0.80)
    if gate.value.status is not en.GateVerdict.PASS:
        raise AssertionError(f"Mask-aware gate failed unexpectedly: {gate.value.to_dict()}")


def test_quarantine_on_corrupted_reconstruction_and_flatline() -> None:
    adapter = en.BraintokenAdapter.load("mouse", force_reference=True)
    flat = np.full((8, 10), 0.5, dtype=np.float64)
    win_flat = adapter.prepare("mouse/calcium", flat, fs=10.0)
    toks_flat = adapter.encode(win_flat)
    dec_flat = adapter.decode_to_physical(toks_flat, win_flat)
    gate_flat = en.audit_reconstruction_fidelity(win_flat, dec_flat)
    if gate_flat.value.status is not en.GateVerdict.QUARANTINED_BOT_MISS:
        raise AssertionError("Flatline zero-variance signal must quarantine as bot_MISS.")
    if en.NeuroMissingReason.DEGENERATE_ZERO_VARIANCE_SIGNAL not in gate_flat.value.r2.reasons:
        raise AssertionError("Expected DEGENERATE_ZERO_VARIANCE_SIGNAL reason.")

    # Low R^2 quarantine when reconstructed waveform is inverted noise
    rng = np.random.default_rng(7)
    real_sig = rng.standard_normal((8, 10))
    win_real = adapter.prepare("mouse/calcium", real_sig, fs=10.0)
    bad_dec = en.DecodedWindow(
        entry="mouse/calcium",
        reconstructed=-real_sig,
        sample_mask=win_real.sample_mask,
        unit="dff",
        is_standardized_only=False,
        backend_mode=en.BackendMode.DETERMINISTIC_PQ_REFERENCE,
    )
    gate_bad = en.audit_reconstruction_fidelity(win_real, bad_dec, min_r2=0.80)
    if gate_bad.value.status is not en.GateVerdict.QUARANTINED_BOT_MISS:
        raise AssertionError("Corrupted reconstruction must quarantine.")
    if gate_bad.value.r2.token() != "bot_MISS[LOW_TOKEN_RECONSTRUCTION_CORR+LOW_TOKEN_RECONSTRUCTION_R2]":
        raise AssertionError(f"Unexpected quarantine token: {gate_bad.value.r2.token()}")


def test_drop_decoder_blocks_subsequent_decode() -> None:
    adapter = en.BraintokenAdapter.load("behavior", force_reference=True)
    win = adapter.prepare("behavior/continuous", np.sin(np.linspace(0, 5, 64)), fs=30.0)
    toks = adapter.encode(win)
    adapter.drop_decoder()
    if adapter.decoder_available:
        raise AssertionError("decoder_available must be False after drop_decoder().")
    with pytest.raises(RuntimeError):
        adapter.decode_to_physical(toks, win)
