"""Narrow ImportError-only ecosystem delegation and standalone ENTER-SIS 4.4 types."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import math
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Generic, Mapping, TypeVar

import numpy as np

from enter_neuro._version import (
    BAR_INCREMENT,
    __kis_version__,
    __result_schema_version__,
    __sis_version__,
    __version__,
)

T = TypeVar("T")


class SiblingParticipationStatus(str, Enum):
    """Independent installation vs interface resolution status across ENTER & BrainToken."""

    NOT_INSTALLED = "NOT_INSTALLED"
    INTERFACE_RESOLVED = "INTERFACE_RESOLVED"


class NeuroMissingReason(str, Enum):
    """Explicit typed missingness catalogue (bot_MISS[<REASON>], never 0.0)."""

    NON_FINITE = "NON_FINITE"
    INSUFFICIENT_OBSERVED_SAMPLES = "INSUFFICIENT_OBSERVED_SAMPLES"
    DEGENERATE_ZERO_VARIANCE_SIGNAL = "DEGENERATE_ZERO_VARIANCE_SIGNAL"
    LOW_TOKEN_RECONSTRUCTION_R2 = "LOW_TOKEN_RECONSTRUCTION_R2"
    LOW_TOKEN_RECONSTRUCTION_CORR = "LOW_TOKEN_RECONSTRUCTION_CORR"
    EMPTY_TOKEN_SEQUENCE = "EMPTY_TOKEN_SEQUENCE"
    INSUFFICIENT_DONORS = "INSUFFICIENT_DONORS"
    RANK_DEFICIENT_DESIGN = "RANK_DEFICIENT_DESIGN"
    ZERO_STANDARD_ERROR = "ZERO_STANDARD_ERROR"
    CONFOUNDER_DEGENERACY = "CONFOUNDER_DEGENERACY"
    SPECIES_INDEPENDENT_CODEBOOK_TRAP = "SPECIES_INDEPENDENT_CODEBOOK_TRAP"
    UNSUPPORTED_TO_PHYSICAL_FMRI = "UNSUPPORTED_TO_PHYSICAL_FMRI"
    UPSTREAM_WEIGHTS_UNAVAILABLE = "UPSTREAM_WEIGHTS_UNAVAILABLE"
    INSUFFICIENT_REGIONS = "INSUFFICIENT_REGIONS"


class NeuroFlagCode(str, Enum):
    """Audited governance and provenance flags attached to NeuroResult envelopes."""

    REFERENCE_BACKEND_ONLY = "REFERENCE_BACKEND_ONLY"
    LIVE_BRAINTOKEN_VERIFIED = "LIVE_BRAINTOKEN_VERIFIED"
    RECONSTRUCTION_GATE_PASSED = "RECONSTRUCTION_GATE_PASSED"
    RECONSTRUCTION_GATE_QUARANTINED = "RECONSTRUCTION_GATE_QUARANTINED"
    SPECIES_FIREWALL_BLOCKED = "SPECIES_FIREWALL_BLOCKED"
    CROSS_SPECIES_SECOND_ORDER_VALID = "CROSS_SPECIES_SECOND_ORDER_VALID"
    BEHAVIOR_SHARED_CHECKPOINT_VALID = "BEHAVIOR_SHARED_CHECKPOINT_VALID"
    CR2_BELL_MCCAFFREY_APPLIED = "CR2_BELL_MCCAFFREY_APPLIED"
    ENTER_CELL_DELEGATED = "ENTER_CELL_DELEGATED"
    PERMUTATION_CALIBRATED = "PERMUTATION_CALIBRATED"
    TOST_EQUIVALENCE_DECLARED = "TOST_EQUIVALENCE_DECLARED"
    TOST_NON_EQUIVALENT = "TOST_NON_EQUIVALENT"
    ADR_005_PRE_EXPERIMENTAL = "ADR_005_PRE_EXPERIMENTAL"


class NeuroMissingValueError(RuntimeError):
    """Raised when attempting to unwrap a missing NeuroLifted value without handling."""


@dataclass(frozen=True)
class NeuroLifted(Generic[T]):
    """Reason-preserving lifted value complying with ENTER-SIS 4.4 (bot_MISS != 0.0).

    Forbids implicit bool(), float(), ordering, and equality coercion so missing
    values never decay to False, 0.0, or NaN at scientific decision boundaries.
    """

    _value: T | None
    reasons: frozenset[NeuroMissingReason] = frozenset()

    def __post_init__(self) -> None:
        if self._value is None and not self.reasons:
            raise ValueError("A missing NeuroLifted value must carry at least one NeuroMissingReason.")
        if self._value is not None and self.reasons:
            raise ValueError("An observed NeuroLifted value cannot carry missing reasons.")

    @classmethod
    def of(cls, value: Any) -> NeuroLifted[float]:
        """Lift a real numeric scalar; non-finite numbers lift cleanly to NON_FINITE."""
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"NeuroLifted.of expects a real number, got {type(value).__name__}.")
        fv = float(value)
        if not math.isfinite(fv):
            return cls(None, frozenset({NeuroMissingReason.NON_FINITE}))
        return cls(fv)

    @classmethod
    def of_int(cls, value: Any) -> NeuroLifted[int]:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"NeuroLifted.of_int expects an int, got {type(value).__name__}.")
        return cls(int(value))

    @classmethod
    def of_value(cls, value: T) -> NeuroLifted[T]:
        if value is None:
            raise TypeError("NeuroLifted.of_value rejects None; call NeuroLifted.missing(reason).")
        return cls(value)

    @classmethod
    def missing(cls, *reasons: NeuroMissingReason) -> NeuroLifted[Any]:
        if not reasons:
            raise ValueError("NeuroLifted.missing requires at least one NeuroMissingReason.")
        for r in reasons:
            if not isinstance(r, NeuroMissingReason):
                raise TypeError(f"Expected NeuroMissingReason, got {type(r).__name__}.")
        return cls(None, frozenset(reasons))

    @property
    def is_present(self) -> bool:
        return self._value is not None

    @property
    def is_missing(self) -> bool:
        return self._value is None

    def unwrap(self) -> T:
        if self._value is None:
            joined = ",".join(sorted(r.value for r in self.reasons))
            raise NeuroMissingValueError(f"Cannot unwrap bot_MISS[{joined}].")
        return self._value

    def token(self) -> str:
        if self._value is not None:
            raise ValueError("Observed NeuroLifted has no bot_MISS token.")
        joined = "+".join(sorted(r.value for r in self.reasons))
        return f"bot_MISS[{joined}]"

    def to_serializable(self) -> Any:
        if self._value is None:
            return self.token()
        return _to_jsonable(self._value)

    def __bool__(self) -> bool:
        raise TypeError("Truthiness on NeuroLifted is forbidden; check .is_present or .is_missing.")

    def __float__(self) -> float:
        raise TypeError("Implicit float() on NeuroLifted is forbidden; call .unwrap().")

    def __int__(self) -> int:
        raise TypeError("Implicit int() on NeuroLifted is forbidden; call .unwrap().")

    def __eq__(self, other: object) -> bool:
        raise TypeError("Direct == on NeuroLifted is forbidden; inspect .is_present and .unwrap().")

    def __lt__(self, other: object) -> bool:
        raise TypeError("Ordering on NeuroLifted is forbidden; inspect .is_present and .unwrap().")

    def __add__(self, other: NeuroLifted[float]) -> NeuroLifted[float]:
        if not isinstance(other, NeuroLifted):
            raise TypeError("NeuroLifted arithmetic requires another NeuroLifted operand.")
        if self._value is None or other._value is None:
            return NeuroLifted(None, self.reasons | other.reasons)
        return NeuroLifted.of(float(self._value) + float(other._value))

    def __sub__(self, other: NeuroLifted[float]) -> NeuroLifted[float]:
        if not isinstance(other, NeuroLifted):
            raise TypeError("NeuroLifted arithmetic requires another NeuroLifted operand.")
        if self._value is None or other._value is None:
            return NeuroLifted(None, self.reasons | other.reasons)
        return NeuroLifted.of(float(self._value) - float(other._value))


@dataclass(frozen=True)
class NeuroFlag:
    code: NeuroFlagCode
    detail: str

    def canonical_key(self) -> str:
        return f"{self.code.value}:{self.detail}"

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code.value, "detail": self.detail}


@dataclass(frozen=True)
class NeuroProvenance:
    function: str
    claim_id: str
    params: Mapping[str, Any]
    input_digests: Mapping[str, str]
    backend_mode: str
    package_version: str = __version__
    sis_version: str = __sis_version__
    kis_version: str = __kis_version__
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError("BAR_INCREMENT invariant violated in NeuroProvenance.")
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        object.__setattr__(self, "input_digests", MappingProxyType(dict(self.input_digests)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "function": self.function,
            "claim_id": self.claim_id,
            "params": _to_jsonable(dict(self.params)),
            "input_digests": _to_jsonable(dict(self.input_digests)),
            "backend_mode": self.backend_mode,
            "package_version": self.package_version,
            "sis_version": self.sis_version,
            "kis_version": self.kis_version,
            "bar_increment": self.bar_increment,
        }


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, NeuroLifted):
        return obj.to_serializable()
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if not math.isfinite(fv):
            return "bot_MISS[NON_FINITE]"
        return fv
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_jsonable(x) for x in obj)
    return obj


@dataclass(frozen=True)
class NeuroResult(Generic[T]):
    """Immutable, SHA-256-digestible result envelope aligned with enter_core.Result."""

    value: T
    flags: tuple[NeuroFlag, ...]
    provenance: NeuroProvenance
    schema: str = __result_schema_version__

    def __post_init__(self) -> None:
        object.__setattr__(self, "flags", tuple(self.flags))

    def has_flag(self, code: NeuroFlagCode) -> bool:
        return any(f.code is code for f in self.flags)

    def scientific_digest(self) -> str:
        payload = {
            "schema": self.schema,
            "value": _to_jsonable(self.value),
            "flags": sorted(f.canonical_key() for f in self.flags),
            "claim_id": self.provenance.claim_id,
            "function": self.provenance.function,
            "params": _to_jsonable(dict(self.provenance.params)),
            "input_digests": _to_jsonable(dict(self.provenance.input_digests)),
            "backend_mode": self.provenance.backend_mode,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "value": _to_jsonable(self.value),
            "flags": [f.to_dict() for f in self.flags],
            "provenance": self.provenance.to_dict(),
            "scientific_digest": self.scientific_digest(),
        }


def sha256_array(arr: np.ndarray) -> str:
    """Deterministic SHA-256 digest of a NumPy array's shape, dtype, and contiguous bytes."""
    contig = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    header = f"{contig.dtype.str}:{contig.shape}:".encode("utf-8")
    h.update(header)
    h.update(contig.tobytes())
    return h.hexdigest()


# Narrow ImportError-only sibling probes (Rule 3.1 of enter-genomics guardrails)
try:
    import enter_core as _enter_core_mod

    HAS_ENTER_CORE = True
    ENTER_CORE_VERSION: str | None = getattr(_enter_core_mod, "__version__", "unknown")
except ImportError:
    _enter_core_mod = None  # type: ignore[assignment]
    HAS_ENTER_CORE = False
    ENTER_CORE_VERSION = None

try:
    import enter_cell as _enter_cell_mod

    HAS_ENTER_CELL = True
    ENTER_CELL_VERSION: str | None = getattr(_enter_cell_mod, "__version__", "unknown")
except ImportError:
    _enter_cell_mod = None  # type: ignore[assignment]
    HAS_ENTER_CELL = False
    ENTER_CELL_VERSION = None

try:
    import enter_spatial as _enter_spatial_mod

    HAS_ENTER_SPATIAL = True
    ENTER_SPATIAL_VERSION: str | None = getattr(_enter_spatial_mod, "__version__", "unknown")
except ImportError:
    _enter_spatial_mod = None  # type: ignore[assignment]
    HAS_ENTER_SPATIAL = False
    ENTER_SPATIAL_VERSION = None

try:
    import cgr_enter as _cgr_enter_mod

    HAS_CGR_ENTER = True
    CGR_ENTER_VERSION: str | None = getattr(_cgr_enter_mod, "__version__", "unknown")
except ImportError:
    _cgr_enter_mod = None  # type: ignore[assignment]
    HAS_CGR_ENTER = False
    CGR_ENTER_VERSION = None

try:
    import braintoken as _braintoken_mod

    HAS_BRAINTOKEN = True
    BRAINTOKEN_VERSION: str | None = getattr(_braintoken_mod, "__version__", "unknown")
except ImportError:
    _braintoken_mod = None  # type: ignore[assignment]
    HAS_BRAINTOKEN = False
    BRAINTOKEN_VERSION = None


def probe_ecosystem() -> dict[str, dict[str, Any]]:
    """Return non-mutating installation and version witnesses across ENTER and BrainToken."""
    table: list[tuple[str, bool, str | None]] = [
        ("braintoken", HAS_BRAINTOKEN, BRAINTOKEN_VERSION),
        ("enter-core", HAS_ENTER_CORE, ENTER_CORE_VERSION),
        ("enter-cell", HAS_ENTER_CELL, ENTER_CELL_VERSION),
        ("enter-spatial", HAS_ENTER_SPATIAL, ENTER_SPATIAL_VERSION),
        ("cgr-enter", HAS_CGR_ENTER, CGR_ENTER_VERSION),
    ]
    out: dict[str, dict[str, Any]] = {}
    for pkg, present, ver in table:
        status = (
            SiblingParticipationStatus.INTERFACE_RESOLVED.value
            if present
            else SiblingParticipationStatus.NOT_INSTALLED.value
        )
        out[pkg] = {
            "available": present,
            "version": ver,
            "status": status,
        }
    return out
