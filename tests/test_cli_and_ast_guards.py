"""Tests for v0.3.0 CLI commands, examples, JSON registries/schemas, and static AST guards."""

from __future__ import annotations

import importlib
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
    if (
        info_json["version"] != "0.3.0"
        or info_json["bar_increment"] != 0
        or info_json["grok_algorithm_count"] != 24
        or info_json["extended_algorithm_count"] != 56
        or info_json["total_algorithm_count"] != 80
    ):
        raise AssertionError(f"Unexpected CLI info output: {info_json}")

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

    if str(REPO_ROOT / "examples") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "examples"))
    import pilot_scz_sst_conjecture as pilot

    pilot_out = pilot.run_pilot()
    if pilot_out["raw_cross_species_status"] != "BLOCKED_SPECIES_INDEPENDENT_CHECKPOINTS":
        raise AssertionError("Pilot cross-species raw-ID guard did not trigger.")


def test_cli_extended_commands_and_examples(capsys: pytest.CaptureFixture[str]) -> None:
    if cli_main(["algorithms"]) != 0:
        raise AssertionError("CLI algorithms subcommand failed.")
    alg_json = json.loads(capsys.readouterr().out)
    if len(alg_json["algorithms"]) != 24 or len(alg_json["emergence_bridges"]) != 11:
        raise AssertionError("Expected 24 baseline algorithms and 11 emergence bridges.")

    if cli_main(["algorithms", "--extended"]) != 0:
        raise AssertionError("CLI algorithms --extended failed.")
    ext_json = json.loads(capsys.readouterr().out)
    if len(ext_json["extended_algorithms"]) != 56 or len(ext_json["combined_80_algorithms"]) != 80:
        raise AssertionError("Expected 56 extended and 80 combined algorithms.")

    extended_cmds = (
        "manuscript-map",
        "observability-audit",
        "fibre-resolution",
        "memory-audit",
        "capacity-audit",
        "survival-atlas",
        "codebook-ablation",
        "drift-audit",
        "transfer-matrix",
        "selective-risk",
        "counterexample-audit",
        "evidence-compile",
        "extended-demo",
        "grok-workbench",
    )
    for cmd in extended_cmds:
        if cli_main([cmd]) != 0:
            raise AssertionError(f"CLI command {cmd!r} failed.")
        parsed = json.loads(capsys.readouterr().out)
        if not isinstance(parsed, dict):
            raise AssertionError(f"CLI command {cmd!r} did not emit JSON object.")

    if str(REPO_ROOT / "examples") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "examples"))
    example_mods = (
        "minimal_observable_supply",
        "joint_nullspace",
        "delayed_query",
        "codebook_ablation",
        "information_survival_atlas",
        "integrated_evidence_demo",
    )
    for mod_name in example_mods:
        mod = importlib.import_module(mod_name)
        res = mod.run_example()
        if not isinstance(res, dict):
            raise AssertionError(f"Example {mod_name} did not return a dict.")
