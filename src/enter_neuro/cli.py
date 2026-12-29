"""Command-line interface for enter-neuro v0.2.0 (`enter-neuro` / `python -m enter_neuro`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

import numpy as np

from enter_neuro._compat import probe_ecosystem
from enter_neuro._version import BAR_INCREMENT, __kis_version__, __sis_version__, __version__
from enter_neuro.adapter import BraintokenAdapter
from enter_neuro.ast_guard import lint_path
from enter_neuro.gates import audit_reconstruction_fidelity
from enter_neuro.grok_algorithms import (
    EMERGENCE_BRIDGE_CATALOG,
    GROK_ALGORITHM_CATALOG,
    STANDING_LEDGER_LOCKS,
    abba_constant_linear_drift_cancellation,
    cyclic_clock_orbit_ceiling_audit,
    epoch_loss_replacement_pilot,
    finite_history_memory_ceiling,
    four_diagnostic_operational_synthesis,
    thermal_energy_reset_recovery_frontier,
)
from enter_neuro.kis_bridge import verify_sha256_manifest
from enter_neuro.registry import CHECKPOINT_SPECS, MODALITY_ENTRIES
from enter_neuro.summaries import summarize_encoded_window


def _cmd_info() -> int:
    payload = {
        "package": "enter-neuro",
        "version": __version__,
        "sis_version": __sis_version__,
        "kis_version": __kis_version__,
        "bar_increment": BAR_INCREMENT,
        "grok_algorithm_count": len(GROK_ALGORITHM_CATALOG),
        "emergence_bridge_count": len(EMERGENCE_BRIDGE_CATALOG),
        "standing_locks": dict(STANDING_LEDGER_LOCKS),
        "ecosystem": probe_ecosystem(),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_entries() -> int:
    payload = {
        "checkpoints": {
            k: {
                "repo_id": v.repo_id,
                "encoder_params": v.encoder_params,
                "total_params": v.total_params,
                "shared_across_species": v.shared_across_species,
            }
            for k, v in CHECKPOINT_SPECS.items()
        },
        "entries": {
            k: {
                "checkpoint": v.checkpoint,
                "layout": v.layout,
                "canvas": list(v.canvas),
                "patch": list(v.patch),
                "token_grid": list(v.token_grid),
                "max_tokens": v.max_tokens,
                "unit": v.default_unit,
                "supports_to_physical": v.supports_to_physical,
            }
            for k, v in MODALITY_ENTRIES.items()
        },
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_algorithms() -> int:
    payload = {
        "source_companion": "https://enter.grok.me",
        "standing_locks": dict(STANDING_LEDGER_LOCKS),
        "emergence_bridges": list(EMERGENCE_BRIDGE_CATALOG),
        "algorithms": list(GROK_ALGORITHM_CATALOG),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_grok_workbench() -> int:
    epoch = epoch_loss_replacement_pilot(
        code_dimension_d=4, small_reach_loss_p=0.60, large_reach_loss_p=0.20, empirical_small_reach_error=0.58
    ).value.to_dict()
    hist = finite_history_memory_ceiling(
        n_history_labels=8, accessible_classical_symbols_m=3, claimed_empirical_accuracy=0.36
    ).value.to_dict()
    clock = cyclic_clock_orbit_ceiling_audit(
        np.zeros(32, dtype=np.float64), orbit_dimension_d=8
    ).value.to_dict()
    thermal = thermal_energy_reset_recovery_frontier(
        transmissivity_eta=0.64, thermal_population_q=0.10, proposed_reset_error=0.15
    ).value.to_dict()
    abba = abba_constant_linear_drift_cancellation(
        np.array([[1.0, 2.5, 2.6, 1.3], [1.2, 2.7, 2.8, 1.5], [0.9, 2.4, 2.5, 1.2]])
    ).value.to_dict()
    synth = four_diagnostic_operational_synthesis(
        within_fibre_diameter=0.08,
        stage1_error_eps=0.01,
        stage2_holder_exponent=0.5,
        stage2_lipschitz_const=1.0,
        accessible_memory_m=8,
        required_labels_n=4,
        n_samples_input=256,
        n_samples_consumed=256,
        complement_leakage_fraction=0.07,
    ).value.to_dict()

    out = {
        "standing_locks": dict(STANDING_LEDGER_LOCKS),
        "epoch_pilot": epoch,
        "history_ceiling": hist,
        "cyclic_clock": clock,
        "thermal_frontier": thermal,
        "abba_drift": abba,
        "four_diagnostic_synthesis": synth,
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_demo() -> int:
    adapter = BraintokenAdapter.load("human", allow_reference_fallback=True)
    rng = np.random.default_rng(20261229)
    t_grid = np.linspace(0.0, 2.0, 256, dtype=np.float64)
    ch_freqs = np.linspace(6.0, 22.0, 16, dtype=np.float64)[:, None]
    eeg = 30e-6 * np.sin(2.0 * np.pi * ch_freqs * t_grid[None, :]) + rng.normal(
        0.0, 2e-6, size=(16, 256)
    )
    eeg[0, 10:18] = np.nan

    window = adapter.prepare("human/eeg", eeg, fs=128.0)
    tokens = adapter.encode(window)
    decoded = adapter.decode_to_physical(tokens, window)
    gate = audit_reconstruction_fidelity(window, decoded, min_r2=0.75, min_pearson_r=0.85)
    summary = summarize_encoded_window(tokens, donor_id="DEMO_DONOR_01", adapter=adapter)

    out = {
        "backend_mode": adapter.backend_mode.value,
        "checkpoint_sha256": tokens.checkpoint_sha256,
        "n_tokens": tokens.n_tokens,
        "grid": list(tokens.grid),
        "gate": gate.value.to_dict(),
        "summary": {
            "mean_codebook_entropy": summary.value.mean_codebook_entropy.to_serializable(),
            "temporal_transition_rate": summary.value.temporal_transition_rate.to_serializable(),
            "latent_effective_rank": summary.value.latent_effective_rank.to_serializable(),
        },
        "scientific_digest": summary.scientific_digest(),
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_ast_audit(paths: Sequence[str]) -> int:
    violations = []
    for p in paths:
        violations.extend(lint_path(p))
    payload = {
        "violation_count": len(violations),
        "violations": [v.to_dict() for v in violations],
    }
    print(json.dumps(payload, indent=2))
    return 0 if len(violations) == 0 else 1


def _cmd_verify_manifest(manifest_path: str) -> int:
    res = verify_sha256_manifest(manifest_path)
    print(json.dumps(res, indent=2))
    return 0 if bool(res["verified"]) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enter-neuro",
        description="ENTER-NEURO v0.2.0 CLI: BrainToken bridge & enter.grok.me algorithmic suite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="Show version, governance locks, and ecosystem availability.")
    sub.add_parser("entries", help="List all 4 BrainToken checkpoints and 16 modality specs.")
    sub.add_parser("algorithms", help="List all 24 enter.grok.me-inspired algorithms and 11 bridges.")
    sub.add_parser("grok-workbench", help="Execute a verification sweep across enter.grok.me workbenches.")
    sub.add_parser("demo", help="Run a synthetic mask-aware human/eeg tokenization & fidelity audit.")

    p_ast = sub.add_parser("ast-audit", help="Run static ENTER-NEURO AST guard on Python/notebook paths.")
    p_ast.add_argument("paths", nargs="+", help="Files or directories to audit.")

    p_man = sub.add_parser("verify-manifest", help="Verify an ENTER-SHA256-MANIFEST/2.0 file.")
    p_man.add_argument("manifest", help="Path to SHA256_MANIFEST.json.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        return _cmd_info()
    if args.command == "entries":
        return _cmd_entries()
    if args.command == "algorithms":
        return _cmd_algorithms()
    if args.command == "grok-workbench":
        return _cmd_grok_workbench()
    if args.command == "demo":
        return _cmd_demo()
    if args.command == "ast-audit":
        return _cmd_ast_audit(args.paths)
    if args.command == "verify-manifest":
        return _cmd_verify_manifest(args.manifest)
    return 2


if __name__ == "__main__":
    sys.exit(main())
