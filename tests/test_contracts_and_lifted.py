"""Tests for ENTER-SIS 4.4 NeuroLifted, NeuroResult, and ecosystem probing."""

from __future__ import annotations

import pytest

import enter_neuro as en


def test_bar_increment_locked_zero() -> None:
    if en.BAR_INCREMENT != 0:
        raise AssertionError("BAR_INCREMENT must be locked at 0.")


def test_lifted_forbids_silent_coercions() -> None:
    val = en.NeuroLifted.of(0.42)
    miss = en.NeuroLifted.missing(en.NeuroMissingReason.LOW_TOKEN_RECONSTRUCTION_R2)

    if not val.is_present or val.is_missing:
        raise AssertionError("Expected val to be present.")
    if not miss.is_missing or miss.is_present:
        raise AssertionError("Expected miss to be missing.")
    if miss.token() != "bot_MISS[LOW_TOKEN_RECONSTRUCTION_R2]":
        raise AssertionError(f"Unexpected token: {miss.token()}")

    with pytest.raises(TypeError):
        bool(val)
    with pytest.raises(TypeError):
        bool(miss)
    with pytest.raises(TypeError):
        float(val)
    with pytest.raises(TypeError):
        float(miss)
    with pytest.raises(TypeError):
        _ = val == miss
    with pytest.raises(TypeError):
        _ = val < miss
    with pytest.raises(en.NeuroMissingValueError):
        miss.unwrap()


def test_lifted_non_finite_and_reason_union() -> None:
    nan_lifted = en.NeuroLifted.of(float("nan"))
    if not nan_lifted.is_missing:
        raise AssertionError("NaN must lift to missing NON_FINITE.")
    if en.NeuroMissingReason.NON_FINITE not in nan_lifted.reasons:
        raise AssertionError("Missing NON_FINITE reason.")

    m2 = en.NeuroLifted.missing(en.NeuroMissingReason.INSUFFICIENT_DONORS)
    combined = nan_lifted + m2
    if not combined.is_missing:
        raise AssertionError("Sum with missing must stay missing.")
    expected = {en.NeuroMissingReason.NON_FINITE, en.NeuroMissingReason.INSUFFICIENT_DONORS}
    if combined.reasons != expected:
        raise AssertionError(f"Expected union of reasons {expected}, got {combined.reasons}.")


def test_result_scientific_digest_deterministic() -> None:
    prov = en.NeuroProvenance(
        function="test.fn",
        claim_id="CLAIM-01",
        params={"alpha": 0.05},
        input_digests={"x": "a" * 64},
        backend_mode="DETERMINISTIC_PQ_REFERENCE",
    )
    r1 = en.NeuroResult(
        value={"score": en.NeuroLifted.of(0.95)},
        flags=(
            en.NeuroFlag(en.NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "d1"),
            en.NeuroFlag(en.NeuroFlagCode.REFERENCE_BACKEND_ONLY, "d2"),
        ),
        provenance=prov,
    )
    r2 = en.NeuroResult(
        value={"score": en.NeuroLifted.of(0.95)},
        flags=(
            en.NeuroFlag(en.NeuroFlagCode.REFERENCE_BACKEND_ONLY, "d2"),
            en.NeuroFlag(en.NeuroFlagCode.ADR_005_PRE_EXPERIMENTAL, "d1"),
        ),
        provenance=prov,
    )
    if r1.scientific_digest() != r2.scientific_digest():
        raise AssertionError("Scientific digest must be invariant to flag order.")


def test_probe_ecosystem_structure() -> None:
    eco = en.probe_ecosystem()
    for key in ("braintoken", "enter-core", "enter-cell", "enter-spatial", "cgr-enter"):
        if key not in eco:
            raise AssertionError(f"Missing {key} in probe_ecosystem.")
        if not isinstance(eco[key]["available"], bool):
            raise AssertionError("available must be bool.")
