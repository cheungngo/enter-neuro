"""ENTER-NEURO static AST guard enforcing ENTER-SIS 4.4 and BrainToken mask safety."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

_ALLOW_RE = re.compile(
    r"#\\s*enter:\\s*allow-(?:zero-fill|broad-except|se-floor|unmasked-decode)\\s+reason=\\S+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NeuroASTViolation:
    file: str
    line: int
    code: str
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "file": self.file,
            "line": self.line,
            "code": self.code,
            "detail": self.detail,
        }


def _is_zero_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_zero_literal(node.operand)
    return False


def _targets_bar_increment(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == "BAR_INCREMENT":
            return True
        if isinstance(sub, ast.Attribute) and sub.attr == "BAR_INCREMENT":
            return True
    return False


def _has_allow_comment(lines: Sequence[str], node: ast.AST) -> bool:
    start = getattr(node, "lineno", 1)
    end = getattr(node, "end_lineno", start)
    if end is None:
        end = start
    for ln in range(max(1, start), min(len(lines), end) + 1):
        if _ALLOW_RE.search(lines[ln - 1]):
            return True
    return False


def _is_decode_or_to_physical_call(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("decode", "to_physical"):
            return True
        if isinstance(node.func, ast.Subscript):
            return _is_decode_or_to_physical_call(node.func.value)
    if isinstance(node, ast.Subscript):
        return _is_decode_or_to_physical_call(node.value)
    return False


def _try_imports_optional_backend(node: ast.Try) -> bool:
    targets = ("enter_core", "enter_cell", "enter_spatial", "cgr_enter", "braintoken")
    for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
        if isinstance(sub, ast.ImportFrom) and sub.module and sub.module.startswith(targets):
            return True
        if isinstance(sub, ast.Import) and any(a.name.startswith(targets) for a in sub.names):
            return True
    return False


def lint_python_source(source: str, *, file_label: str = "<memory>") -> list[NeuroASTViolation]:
    """Scan Python source for silent missingness coercions, BAR_INCREMENT mutation, and unmasked decode summaries."""
    lines = source.splitlines()
    try:
        tree = ast.parse(source, filename=file_label)
    except SyntaxError as exc:
        ln = exc.lineno if exc.lineno is not None else 1
        return [NeuroASTViolation(file_label, ln, "SYNTAX_ERROR", str(exc.msg))]

    violations: list[NeuroASTViolation] = []
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 1)

        if isinstance(node, ast.AugAssign) and _targets_bar_increment(node.target):
            violations.append(
                NeuroASTViolation(file_label, lineno, "BANNED_BAR_INCREMENT_MUTATION", "Augmented BAR_INCREMENT mutation.")
            )
        elif isinstance(node, ast.Assign):
            if any(_targets_bar_increment(t) for t in node.targets) and not _is_zero_literal(node.value):
                violations.append(
                    NeuroASTViolation(file_label, lineno, "BANNED_BAR_INCREMENT_MUTATION", "BAR_INCREMENT must stay 0.")
                )
        elif isinstance(node, ast.AnnAssign) and _targets_bar_increment(node.target):
            if node.value is not None and not _is_zero_literal(node.value):
                violations.append(
                    NeuroASTViolation(file_label, lineno, "BANNED_BAR_INCREMENT_MUTATION", "BAR_INCREMENT != 0 forbidden.")
                )

        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            if any(_is_zero_literal(v) for v in node.values[1:]) and not _has_allow_comment(lines, node):
                violations.append(
                    NeuroASTViolation(file_label, lineno, "BANNED_OR_ZERO_FALLBACK", "`x or 0` silent zero fallback.")
                )

        if isinstance(node, ast.Call):
            func = node.func
            fn_name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")
            if fn_name in ("nan_to_num", "nansum") and not _has_allow_comment(lines, node):
                violations.append(
                    NeuroASTViolation(file_label, lineno, f"BANNED_{fn_name.upper()}", f"{fn_name} coerces missingness to 0.")
                )
            elif fn_name in ("fillna", "fill_null", "fill_nan"):
                if any(_is_zero_literal(a) for a in node.args) and not _has_allow_comment(lines, node):
                    violations.append(
                        NeuroASTViolation(file_label, lineno, "BANNED_FILLNA_ZERO", f"{fn_name}(0) violates bot_MISS != 0.0.")
                    )
            elif isinstance(func, ast.Attribute) and func.attr == "get":
                if len(node.args) >= 2 and _is_zero_literal(node.args[1]) and not _has_allow_comment(lines, node):
                    violations.append(
                        NeuroASTViolation(file_label, lineno, "BANNED_GET_DEFAULT_ZERO", ".get(k, 0) hides missing keys.")
                    )
            elif fn_name in ("mean", "std", "var", "corrcoef") and not _has_allow_comment(lines, node):
                # Neuro-specific rule: forbid np.mean(tokenizer.decode(...)) or window.to_physical(...).mean()
                direct_target = (
                    isinstance(func, ast.Attribute) and _is_decode_or_to_physical_call(func.value)
                )
                arg_target = any(_is_decode_or_to_physical_call(a) for a in node.args)
                if direct_target or arg_target:
                    violations.append(
                        NeuroASTViolation(
                            file_label,
                            lineno,
                            "BANNED_UNMASKED_DECODE_SUMMARY",
                            "Summary statistic directly over unmasked decode/to_physical includes zero-filled masked positions.",
                        )
                    )

        if isinstance(node, ast.Try) and _try_imports_optional_backend(node):
            for h in node.handlers:
                broad = h.type is None or (isinstance(h.type, ast.Name) and h.type.id in ("Exception", "BaseException"))
                if broad and not _has_allow_comment(lines, h):
                    violations.append(
                        NeuroASTViolation(
                            file_label,
                            getattr(h, "lineno", lineno),
                            "BANNED_BROAD_BACKEND_FALLBACK",
                            "Catch ImportError only around optional backend imports.",
                        )
                    )

    violations.sort(key=lambda v: (v.file, v.line, v.code))
    return violations


def lint_path(target: str | Path) -> list[NeuroASTViolation]:
    """Recursively lint `.py` and `.ipynb` files under `target`."""
    p = Path(target)
    files: list[Path] = []
    if p.is_file():
        files.append(p)
    else:
        files.extend(sorted(p.rglob("*.py")))
        files.extend(sorted(p.rglob("*.ipynb")))

    all_violations: list[NeuroASTViolation] = []
    for fp in files:
        if fp.name == "ast_guard.py":
            continue
        text = fp.read_text(encoding="utf-8")
        if fp.suffix == ".ipynb":
            nb = json.loads(text)
            cells = nb["cells"] if "cells" in nb else []
            for idx, cell in enumerate(cells):
                ctype = cell["cell_type"] if "cell_type" in cell else ""
                if ctype == "code":
                    src = cell["source"] if "source" in cell else ""
                    if isinstance(src, list):
                        src = "".join(src)
                    all_violations.extend(lint_python_source(src, file_label=f"{fp}#cell{idx}"))
        else:
            all_violations.extend(lint_python_source(text, file_label=str(fp)))
    return all_violations
