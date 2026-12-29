"""Tests for CLI commands, pilot example, and static AST guard enforcement."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import enter_neuro as en
from enter_neuro.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_own_repository_has_zero_ast_violations() -> None:
    for sub in ("src", "tests", "examples"):
        viols = en.lint_path(REPO_ROOT / sub)
        if viols:
            raise AssertionError(f"AST violations in {sub}: {[v.to_dict() for v in viols]}")


def test_ast_guard_catches_banned_patterns() -> None:
    bad_snippets = [
        ("BAR_INCREMENT = 1\n", "BANNED_BAR_INCREMENT_MUTATION"),
        ("x = val or 0\n", "BANNED_OR_ZERO_FALLBACK"),
        ("y = np.nan_to_num(arr)\n", "BANNED_NAN_TO_NUM"),
        ("z = d.get('k', 0)\n", "BANNED_GET_DEFAULT_ZERO"),
        ("m = np.mean(window.to_physical(decoded))\n", "BANNED_UNMASKED_DECODE_SUMMARY"),
        (
            "try:\n    import braintoken\nexcept Exception:\n    pass\n",
            "BANNED_BROAD_BACKEND_FALLBACK",
        ),
    ]
    for code_src, expected_rule in bad_snippets:
        viols = en.lint_python_source(code_src)
        codes = {v.code for v in viols}
        if expected_rule not in codes:
            raise AssertionError(f"Expected {expected_rule} for {code_src!r}, got {codes}.")


def test_cli_subcommands_and_pilot(capsys: pytest.CaptureFixture[str]) -> None:
    if cli_main(["info"]) != 0:
        raise AssertionError("CLI info failed.")
    info_json = json.loads(capsys.readouterr().out)
    if info_json["version"] != "0.2.0" or info_json["bar_increment"] != 0 or info_json["grok_algorithm_count"] != 24:
        raise AssertionError("Unexpected CLI info output.")

    if cli_main(["entries"]) != 0:
        raise AssertionError("CLI entries failed.")
    entries_json = json.loads(capsys.readouterr().out)
    if len(entries_json["entries"]) != 16:
        raise AssertionError("CLI entries must list all 16 BrainToken modalities.")

    if cli_main(["demo"]) != 0:
        raise AssertionError("CLI demo failed.")
    demo_json = json.loads(capsys.readouterr().out)
    if demo_json["gate"]["status"] != "PASS":
        raise AssertionError(f"CLI demo reconstruction gate did not pass: {demo_json}")

    if cli_main(["ast-audit", str(REPO_ROOT / "src")]) != 0:
        raise AssertionError("CLI ast-audit failed on src/.")
    _ = capsys.readouterr()

    # Execute examples/pilot_scz_sst_conjecture.py
    sys.path.insert(0, str(REPO_ROOT / "examples"))
    import pilot_scz_sst_conjecture as pilot

    pilot_out = pilot.run_pilot()
    if pilot_out["raw_cross_species_status"] != "BLOCKED_SPECIES_INDEPENDENT_CHECKPOINTS":
        raise AssertionError("Pilot cross-species raw-ID guard did not trigger.")



def test_cli_algorithms_and_grok_workbench(capsys: pytest.CaptureFixture[str]) -> None:
    if cli_main(["algorithms"]) != 0:
        raise AssertionError("CLI algorithms subcommand failed.")
    alg_json = json.loads(capsys.readouterr().out)
    if len(alg_json["algorithms"]) != 24 or len(alg_json["emergence_bridges"]) != 11:
        raise AssertionError("Expected 24 algorithms and 11 emergence bridges.")

    if cli_main(["grok-workbench"]) != 0:
        raise AssertionError("CLI grok-workbench subcommand failed.")
    wb_json = json.loads(capsys.readouterr().out)
    if wb_json["standing_locks"]["cortical_register_bar"] != "0/3":
        raise AssertionError("Cortical register lock must stay 0/3.")
