"""Tests for cross-species codebook guards, CKA/RSA, VPVNP-Neuro-Bridge-0, and TOST."""

from __future__ import annotations

import numpy as np

import enter_neuro as en


def test_cross_species_raw_codebook_firewall_blocks_mouse_vs_human() -> None:
    h_ad = en.BraintokenAdapter.load("human", force_reference=True)
    m_ad = en.BraintokenAdapter.load("mouse", force_reference=True)
    b_ad = en.BraintokenAdapter.load("behavior", force_reference=True)

    h_tok = h_ad.encode(h_ad.prepare("human/eeg", np.sin(np.linspace(0, 8, 8 * 32)).reshape(8, 32), fs=128.0))
    h_fmri = h_ad.encode(
        h_ad.prepare("human/fmri_static", np.cos(np.linspace(0, 8, 8 * 8 * 8)).reshape(1, 8, 8, 8), fs=0.0)
    )
    m_tok = m_ad.encode(m_ad.prepare("mouse/calcium", np.sin(np.linspace(0, 4, 8 * 10)).reshape(8, 10), fs=10.0))

    # Cross-species neural raw-ID comparison MUST be blocked
    cross_res = en.audit_raw_codebook_compatibility(h_tok, m_tok)
    if cross_res.value.status is not en.RawCodebookCompatibility.BLOCKED_SPECIES_INDEPENDENT_CHECKPOINTS:
        raise AssertionError("Mouse vs Human neural raw codebook IDs must be blocked!")
    if not cross_res.has_flag(en.NeuroFlagCode.SPECIES_FIREWALL_BLOCKED):
        raise AssertionError("Missing SPECIES_FIREWALL_BLOCKED flag.")

    # Within-human cross-modal (EEG vs fMRI) shares checkpoint & must be allowed
    within_res = en.audit_raw_codebook_compatibility(h_tok, h_fmri)
    if within_res.value.status is not en.RawCodebookCompatibility.VALID_SAME_CHECKPOINT:
        raise AssertionError("Within-human cross-modal raw codebook check must be allowed.")
    if not within_res.value.jaccard_codebook_overlap.is_present:
        raise AssertionError("Expected observed Jaccard overlap for same checkpoint.")

    # Cross-species `behavior/continuous` shares checkpoint & must be marked shared-behavior valid
    b1 = b_ad.encode(b_ad.prepare("behavior/continuous", np.sin(np.linspace(0, 6, 64)), fs=30.0))
    b2 = b_ad.encode(b_ad.prepare("behavior/continuous", np.sin(np.linspace(0, 6, 64) + 0.1), fs=30.0))
    beh_res = en.audit_raw_codebook_compatibility(b1, b2)
    if beh_res.value.status is not en.RawCodebookCompatibility.VALID_SHARED_BEHAVIOR_CHECKPOINT:
        raise AssertionError("Behavior checkpoint should be VALID_SHARED_BEHAVIOR_CHECKPOINT.")


def test_cross_species_second_order_cka_and_rsa_detects_shared_geometry() -> None:
    rng = np.random.default_rng(2026)
    # 10 matched task/pharmacological conditions rotated into distinct species subspaces
    latent_true = rng.standard_normal((10, 6))
    rot_mouse, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    rot_human, _ = np.linalg.qr(rng.standard_normal((64, 64)))

    mouse_cond = latent_true @ rot_mouse[:6, :] + rng.normal(0.0, 0.05, size=(10, 64))
    human_cond = latent_true @ rot_human[:6, :] + rng.normal(0.0, 0.05, size=(10, 64))

    rep = en.cross_species_cka_rsa_audit(
        mouse_cond, human_cond, species_a="mouse", species_b="human", n_permutations=299
    ).value
    if rep.linear_cka.unwrap() < 0.85:
        raise AssertionError(f"Expected high rotation-invariant CKA, got {rep.linear_cka.unwrap()}.")
    if rep.spearman_rsa.unwrap() < 0.85:
        raise AssertionError(f"Expected high rotation-invariant RSA, got {rep.spearman_rsa.unwrap()}.")
    if rep.empirical_p_cka.unwrap() > 0.01 or rep.empirical_p_rsa.unwrap() > 0.01:
        raise AssertionError("Expected significant permutation p-values for shared geometry.")


def test_vpvnp_neuro_bridge_0_autocorrelated_null_calibration() -> None:
    audit = en.vpvnp_neuro_bridge_0_audit(n_pairs=60, n_timepoints=120, ar1_phi=0.7, rng_seed=20261229)
    if not bool(audit["calibrated"]):
        raise AssertionError(f"VPVNP-Neuro-Bridge-0 failed calibration: {audit}")


def test_token_washout_tost_distinguishes_equivalence_shift_and_underpowered() -> None:
    rng = np.random.default_rng(314)
    base = rng.normal(0.50, 0.03, size=30)
    wash_eq = base + rng.normal(0.002, 0.015, size=30)
    rep_eq = en.token_washout_tost(base, wash_eq, equivalence_margin=0.05).value
    if rep_eq.verdict is not en.TOSTVerdict.EQUIVALENT_RETURN_TO_BASELINE:
        raise AssertionError(f"Expected equivalence, got {rep_eq.to_dict()}.")

    wash_shift = base + 0.12 + rng.normal(0.0, 0.02, size=30)
    rep_sh = en.token_washout_tost(base, wash_shift, equivalence_margin=0.05).value
    if rep_sh.verdict is not en.TOSTVerdict.PERSISTENT_SHIFT:
        raise AssertionError(f"Expected persistent shift, got {rep_sh.to_dict()}.")

    # Noisy underpowered 5-donor sample: non-significant difference p >= 0.05 MUST NOT claim equivalence
    b_noisy = np.array([0.1, 0.9, -0.4, 0.6, 0.2])
    w_noisy = np.array([0.3, 0.4, 0.1, 0.8, -0.2])
    rep_inc = en.token_washout_tost(b_noisy, w_noisy, equivalence_margin=0.05).value
    if rep_inc.verdict is not en.TOSTVerdict.INCONCLUSIVE_UNDERPOWERED:
        raise AssertionError(f"Noisy null NHST must not claim TOST equivalence: {rep_inc.to_dict()}.")
