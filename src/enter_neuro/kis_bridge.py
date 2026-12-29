"""ENTER-KIS 2.0 graph export, BrainRosetta EC-000 cards, sealed int16 archives, and SHA-256 manifests."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from enter_neuro._compat import NeuroLifted, sha256_array
from enter_neuro._version import BAR_INCREMENT, __kis_version__, __sis_version__, __version__
from enter_neuro.adapter import BackendMode, BraintokenAdapter, EncodedTokens
from enter_neuro.gates import GateVerdict, ReconstructionGateReport


def build_kis2_neuro_entity(
    *,
    entity_id: str,
    canonical_name: str,
    entry: str,
    is_behavior: bool = False,
    quarantined: bool = False,
    study_count: int = 1,
    suite_count: int = 1,
    aliases: Sequence[str] = (),
) -> dict[str, Any]:
    """Create an `enter-connections` schema-compliant NEURO_TOKEN_MOTIF or BEHAVIOR_TOKEN_MOTIF entity."""
    entity_type = "BEHAVIOR_TOKEN_MOTIF" if is_behavior else "NEURO_TOKEN_MOTIF"
    return {
        "entity_id": entity_id,
        "entity_type": entity_type,
        "canonical_name": canonical_name,
        "aliases": list(aliases),
        "modality_entry": entry,
        "reference_version": f"enter-neuro/{__version__}+braintoken/0.1.0",
        "quarantined": bool(quarantined),
        "study_count": int(study_count),
        "suite_count": int(suite_count),
    }


def adjudicate_neuro_bridge_tier(
    *,
    reconstruction_passed: bool,
    association_p: NeuroLifted[float],
    null_firewall_passed: bool,
    backend_mode: BackendMode,
    cross_species_raw_id_blocked: bool = False,
    alpha: float = 0.05,
) -> tuple[str, list[str], list[str]]:
    """Fail-closed ENTER-SIS 4.4 / ENTER-KIS 2.0 tier adjudication (never defaults to Tier A)."""
    flags: list[str] = ["ADR_005_PRE_EXPERIMENTAL"]
    missing_tokens: list[str] = []

    if cross_species_raw_id_blocked:
        flags.append("SPECIES_INDEPENDENT_CODEBOOK_TRAP")
        missing_tokens.append("bot_MISS[SPECIES_INDEPENDENT_CODEBOOK_TRAP]")
        return "Tier D", flags, missing_tokens

    if not reconstruction_passed:
        flags.append("RECONSTRUCTION_GATE_QUARANTINED")
        missing_tokens.append("bot_MISS[LOW_TOKEN_RECONSTRUCTION_R2]")
        return "Tier D", flags, missing_tokens

    if association_p.is_missing:
        flags.append("MISSING_ASSOCIATION_EVIDENCE")
        missing_tokens.append(association_p.token())
        return "Tier D", flags, missing_tokens

    p_val = float(association_p.unwrap())
    if not null_firewall_passed or p_val >= alpha:
        flags.append("HONEST_NULL_OR_FIREWALL_ATTENUATED")
        return "Tier D", flags, missing_tokens

    if backend_mode is BackendMode.DETERMINISTIC_PQ_REFERENCE:
        flags.append("REFERENCE_BACKEND_ONLY")
        return "Tier B", flags, missing_tokens

    flags.append("LIVE_BRAINTOKEN_VERIFIED")
    if p_val < 0.005:
        return "Tier A+", flags, missing_tokens
    return "Tier A", flags, missing_tokens


def build_kis2_two_hop_bridge(
    *,
    connection_id: str,
    molecular_entity_id: str,
    neuro_motif_entity: Mapping[str, Any],
    phenotype_entity_id: str,
    supporting_studies: Sequence[str],
    supporting_suites: Sequence[str],
    reconstruction_passed: bool,
    association_p: NeuroLifted[float],
    null_firewall_passed: bool,
    backend_mode: BackendMode,
    cross_species_raw_id_blocked: bool = False,
    evidence_score: float | None = None,
    priority_score: float | None = None,
) -> dict[str, Any]:
    """Build a validated `ENTER-NEURO-KIS2-BRIDGE/1.0` envelope for `enter-connections`."""
    tier, flags, miss_tokens = adjudicate_neuro_bridge_tier(
        reconstruction_passed=reconstruction_passed,
        association_p=association_p,
        null_firewall_passed=null_firewall_passed,
        backend_mode=backend_mode,
        cross_species_raw_id_blocked=cross_species_raw_id_blocked,
    )
    neuro_id = str(neuro_motif_entity["entity_id"])
    connection = {
        "connection_id": connection_id,
        "algorithm_id": "ENTER-NEURO-2HOP-KIS2",
        "connection_type": "MOLECULAR_TO_NEURO_TOKEN_TO_PHENOTYPE",
        "title": f"{molecular_entity_id} -> {neuro_id} -> {phenotype_entity_id}",
        "entities": [molecular_entity_id, neuro_id, phenotype_entity_id],
        "supporting_studies": list(supporting_studies),
        "supporting_suites": list(supporting_suites),
        "evidence_score": evidence_score if tier != "Tier D" else None,
        "priority_score": priority_score,
        "tier": tier,
        "flags": flags,
    }
    return {
        "schema": "ENTER-NEURO-KIS2-BRIDGE/1.0",
        "kis_version": __kis_version__,
        "sis_version": __sis_version__,
        "entities": [dict(neuro_motif_entity)],
        "connections": [connection],
        "missingness_tokens": miss_tokens,
        "bar_increment": BAR_INCREMENT,
    }


def build_brainrosetta_manifest_entry(
    *,
    dataset_id: str,
    upstream_source: str,
    entry: str,
    n_subjects: int,
    data_license: str,
    open_tier: str = "OPEN_STRICT",
) -> dict[str, Any]:
    """Create an EC-000 discovery record distinguishing Apache-2.0 model weights from dataset licenses."""
    if open_tier not in ("OPEN_STRICT", "OPEN_EXTENDED", "RESTRICTED_QUARANTINED"):
        raise ValueError(f"Invalid EC-000 open_tier {open_tier!r}.")
    if n_subjects <= 0:
        raise ValueError("n_subjects must be positive.")
    return {
        "schema": "EC000-BRAINROSETTA-COHORT/1.0",
        "dataset_id": dataset_id,
        "upstream_source": upstream_source,
        "modality_entry": entry,
        "n_subjects": int(n_subjects),
        "data_license": data_license,
        "tokenizer_code_license": "Apache-2.0",
        "open_tier": open_tier,
        "bar_increment": BAR_INCREMENT,
    }


def save_sealed_token_archive(
    archive_base_path: str | Path,
    tokens: EncodedTokens,
    *,
    gate_report: ReconstructionGateReport | None = None,
) -> tuple[Path, Path]:
    """Save compact int16 `[N, 8]` token archive (`.npz`) and SHA-256-sealed metadata (`.json`)."""
    base = Path(archive_base_path)
    if base.suffix == ".npz":
        npz_path = base
        meta_path = base.with_suffix(".meta.json")
    else:
        npz_path = Path(str(base) + ".npz")
        meta_path = Path(str(base) + ".meta.json")

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    ids_i16 = np.ascontiguousarray(tokens.ids, dtype=np.int16)
    mask_bool = np.ascontiguousarray(tokens.token_mask, dtype=bool)
    grid_arr = np.asarray(tokens.grid, dtype=np.int32)

    np.savez_compressed(
        npz_path,
        ids=ids_i16,
        token_mask=mask_bool,
        grid=grid_arr,
    )

    if gate_report is None:
        gate_status = "NOT_EVALUATED"
        r2_ser: Any = "bot_MISS[NOT_EVALUATED]"
    else:
        gate_status = gate_report.status.value
        r2_ser = gate_report.r2.to_serializable()

    meta = {
        "schema": "ENTER-NEURO-ARCHIVE/1.0",
        "entry": tokens.entry,
        "species": tokens.checkpoint,
        "backend_mode": tokens.backend_mode.value,
        "checkpoint_sha256": tokens.checkpoint_sha256,
        "n_tokens": tokens.n_tokens,
        "n_codebooks": int(ids_i16.shape[1]),
        "grid": [int(g) for g in tokens.grid],
        "ids_sha256": sha256_array(ids_i16),
        "npz_file_sha256": _sha256_file(npz_path),
        "reconstruction_gate_status": gate_status,
        "reconstruction_r2": r2_ser,
        "bar_increment": BAR_INCREMENT,
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return npz_path, meta_path


def load_sealed_token_archive(
    npz_path: str | Path,
    meta_path: str | Path,
    adapter: BraintokenAdapter,
) -> EncodedTokens:
    """Restore EncodedTokens from `.npz` + `.meta.json`, verifying file, array, and checkpoint SHA-256."""
    npz_p = Path(npz_path)
    meta_p = Path(meta_path)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if meta["schema"] != "ENTER-NEURO-ARCHIVE/1.0":
        raise ValueError(f"Unsupported token archive schema {meta['schema']!r}.")

    actual_npz_sha = _sha256_file(npz_p)
    if actual_npz_sha != meta["npz_file_sha256"]:
        raise ValueError("Tampered or corrupted .npz token archive: file SHA-256 mismatch.")

    with np.load(npz_p, allow_pickle=False) as data:
        ids_i16 = np.ascontiguousarray(data["ids"], dtype=np.int16)
        mask_bool = np.ascontiguousarray(data["token_mask"], dtype=bool)
        grid_tup = tuple(int(x) for x in data["grid"].tolist())

    if sha256_array(ids_i16) != meta["ids_sha256"]:
        raise ValueError("Token IDs array SHA-256 mismatch against sidecar metadata.")

    return adapter.from_ids(
        str(meta["entry"]),
        ids_i16,
        mask_bool,
        grid=grid_tup,
        checkpoint_sha256=str(meta["checkpoint_sha256"]),
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _merkle_root(leaves: Sequence[str]) -> str:
    if not leaves:
        return hashlib.sha256(b"ENTER-EMPTY-MERKLE").hexdigest()
    level = [bytes.fromhex(x) for x in leaves]
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < len(level) else left
            nxt.append(hashlib.sha256(left + right).digest())
        level = nxt
    return level[0].hex()


def seal_sha256_manifest(
    root_dir: str | Path,
    manifest_rel_path: str = "manifests/SHA256_MANIFEST.json",
) -> dict[str, Any]:
    """Generate a dual-verified `ENTER-SHA256-MANIFEST/2.0` ledger with binary Merkle root."""
    root = Path(root_dir).resolve()
    manifest_target = (root / manifest_rel_path).resolve()
    manifest_target.parent.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    leaf_hashes: list[str] = []

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.resolve() == manifest_target:
            continue
        rel = p.relative_to(root).as_posix()
        parts = rel.split("/")
        if any(
            part in ("__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".git")
            or part.endswith(".egg-info")
            for part in parts
        ):
            continue
        if p.suffix in (".pyc", ".pyo"):
            continue
        digest = _sha256_file(p)
        size = p.stat().st_size
        entries.append({"path": rel, "sha256": digest, "bytes": size})
        leaf_hashes.append(hashlib.sha256(f"{rel}:{digest}:{size}".encode("utf-8")).hexdigest())

    manifest = {
        "schema": "ENTER-SHA256-MANIFEST/2.0",
        "package": f"enter-neuro/{__version__}",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(entries),
        "merkle_root": _merkle_root(leaf_hashes),
        "bar_increment": BAR_INCREMENT,
        "files": entries,
    }
    manifest_target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_sha256_manifest(manifest_path: str | Path, root_dir: str | Path | None = None) -> dict[str, Any]:
    """Verify every sealed file digest, byte size, and Merkle root in `ENTER-SHA256-MANIFEST/2.0`."""
    mp = Path(manifest_path).resolve()
    root = Path(root_dir).resolve() if root_dir is not None else mp.parent.parent.resolve()
    data = json.loads(mp.read_text(encoding="utf-8"))
    if data["schema"] != "ENTER-SHA256-MANIFEST/2.0":
        raise ValueError(f"Unexpected manifest schema {data['schema']!r}.")

    mismatches: list[str] = []
    leaf_hashes: list[str] = []
    for item in data["files"]:
        rel = str(item["path"])
        expected_sha = str(item["sha256"])
        expected_bytes = int(item["bytes"])
        fp = root / rel
        if not fp.is_file():
            mismatches.append(f"MISSING:{rel}")
            continue
        actual_sha = _sha256_file(fp)
        actual_bytes = fp.stat().st_size
        if actual_sha != expected_sha or actual_bytes != expected_bytes:
            mismatches.append(f"MISMATCH:{rel}")
        leaf_hashes.append(
            hashlib.sha256(f"{rel}:{actual_sha}:{actual_bytes}".encode("utf-8")).hexdigest()
        )

    actual_merkle = _merkle_root(leaf_hashes)
    if "merkle_root" in data and actual_merkle != data["merkle_root"]:
        mismatches.append("MERKLE_ROOT_MISMATCH")

    return {
        "verified": len(mismatches) == 0,
        "checked_files": len(data["files"]),
        "merkle_root": actual_merkle,
        "mismatches": mismatches,
    }
