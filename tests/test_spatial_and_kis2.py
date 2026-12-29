"""Tests for 3D fMRI parcellation, Moran spectral surrogates, KIS 2.0 export, and SHA-256 archives."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import enter_neuro as en


def test_fmri_parcellation_and_moran_spectral_coupling() -> None:
    rng = np.random.default_rng(808)
    adapter = en.BraintokenAdapter.load("human", force_reference=True)
    vol = rng.normal(0.0, 1.0, size=(1, 16, 16, 16))
    win = adapter.prepare("human/fmri_static", vol, fs=0.0)
    toks = adapter.encode(win)

    # Spatial token grid is (2, 2, 2) = 8 parcels (IDs 1..8)
    parcel_grid = np.arange(1, 9, dtype=np.int32).reshape(2, 2, 2)
    profiles = en.parcellate_fmri_tokens(toks, parcel_grid, adapter=adapter)
    if len(profiles) != 8 or any(p.n_tokens != 1 for p in profiles.values()):
        raise AssertionError("Expected 8 populated fMRI parcels with 1 token each.")

    # Test spatial transcriptomic coupling across 24 cortical parcels
    coords = rng.uniform(-60.0, 60.0, size=(24, 3))
    gene_sst = np.sin(coords[:, 0] / 25.0) + rng.normal(0.0, 0.15, size=24)
    tok_score = 0.85 * gene_sst + rng.normal(0.0, 0.2, size=24)

    coup = en.spatial_transcriptomic_token_coupling(
        tok_score, gene_sst, coords, kernel_length_mm=30.0, n_permutations=249
    ).value
    if coup.pearson_r.unwrap() < 0.75:
        raise AssertionError("Expected strong positive cortical coupling.")
    if coup.moran_empirical_p_pearson.unwrap() > 0.05:
        raise AssertionError("Expected significant Moran-calibrated coupling p-value.")


def test_sealed_token_archive_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    adapter = en.BraintokenAdapter.load("mouse", force_reference=True)
    dff = np.sin(np.linspace(0.0, 9.0, 16 * 10)).reshape(16, 10)
    win = adapter.prepare("mouse/calcium", dff, fs=10.0)
    toks = adapter.encode(win)
    dec = adapter.decode_to_physical(toks, win)
    gate = en.audit_reconstruction_fidelity(win, dec, min_r2=0.70, min_pearson_r=0.80)

    npz_p, meta_p = en.save_sealed_token_archive(tmp_path / "mouse_calc_01", toks, gate_report=gate.value)
    restored = en.load_sealed_token_archive(npz_p, meta_p, adapter)
    if not np.array_equal(restored.ids, toks.ids):
        raise AssertionError("Restored int16 token IDs did not match original.")

    # Wrong checkpoint adapter must fail SHA-256 verification
    human_adapter = en.BraintokenAdapter.load("human", force_reference=True)
    with pytest.raises(ValueError):
        en.load_sealed_token_archive(npz_p, meta_p, human_adapter)

    # Tampering with .npz bytes must fail file SHA-256 verification
    raw = bytearray(npz_p.read_bytes())
    raw[-1] ^= 0xFF
    npz_p.write_bytes(bytes(raw))
    with pytest.raises(ValueError):
        en.load_sealed_token_archive(npz_p, meta_p, adapter)


def test_kis2_bridge_tier_gating_and_manifest_sealing(tmp_path: Path) -> None:
    entity = en.build_kis2_neuro_entity(
        entity_id="NEURO:KCC2_INHIBITORY_MOTIF",
        canonical_name="KCC2 Cortical Inhibitory Token Motif",
        entry="human/meg",
    )
    # Reference backend caps empirical tier at Tier B even when p < 0.001
    b_ref = en.build_kis2_two_hop_bridge(
        connection_id="CONN-01",
        molecular_entity_id="GENE:SLC12A5",
        neuro_motif_entity=entity,
        phenotype_entity_id="MONDO:0005090",
        supporting_studies=["S1"],
        supporting_suites=["SUITE1"],
        reconstruction_passed=True,
        association_p=en.NeuroLifted.of(1e-4),
        null_firewall_passed=True,
        backend_mode=en.BackendMode.DETERMINISTIC_PQ_REFERENCE,
    )
    if b_ref["connections"][0]["tier"] != "Tier B":
        raise AssertionError("Reference backend must cap at Tier B (never impersonating live S1_GOLD A+).")

    # Live backend with p < 0.005 promotes to Tier A+
    b_live = en.build_kis2_two_hop_bridge(
        connection_id="CONN-02",
        molecular_entity_id="GENE:SLC12A5",
        neuro_motif_entity=entity,
        phenotype_entity_id="MONDO:0005090",
        supporting_studies=["S1"],
        supporting_suites=["SUITE1"],
        reconstruction_passed=True,
        association_p=en.NeuroLifted.of(1e-4),
        null_firewall_passed=True,
        backend_mode=en.BackendMode.LIVE_BRAINTOKEN,
    )
    if b_live["connections"][0]["tier"] != "Tier A+":
        raise AssertionError("Live verified BrainToken with p=1e-4 should adjudicate to Tier A+.")

    # Cross-species raw-ID trap forces Tier D + bot_MISS
    b_trap = en.build_kis2_two_hop_bridge(
        connection_id="CONN-03",
        molecular_entity_id="GENE:SLC12A5",
        neuro_motif_entity=entity,
        phenotype_entity_id="MONDO:0005090",
        supporting_studies=["S1"],
        supporting_suites=["SUITE1"],
        reconstruction_passed=True,
        association_p=en.NeuroLifted.of(1e-4),
        null_firewall_passed=True,
        backend_mode=en.BackendMode.LIVE_BRAINTOKEN,
        cross_species_raw_id_blocked=True,
    )
    if b_trap["connections"][0]["tier"] != "Tier D" or not b_trap["missingness_tokens"]:
        raise AssertionError("Cross-species raw-ID trap must quarantine to Tier D.")

    # Test ENTER-SHA256-MANIFEST/2.0 sealing and verification
    (tmp_path / "sample.json").write_text('{"ok": true}\n', encoding="utf-8")
    en.seal_sha256_manifest(tmp_path)
    ver = en.verify_sha256_manifest(tmp_path / "manifests" / "SHA256_MANIFEST.json", tmp_path)
    if not bool(ver["verified"]) or ver["checked_files"] != 1:
        raise AssertionError(f"Manifest verification failed: {ver}")
