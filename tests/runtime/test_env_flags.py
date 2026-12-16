"""Guard test: every FoldJet env var is declared in ``foldjet.env``."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from foldjet import env

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "foldjet"
DOC = REPO / "docs" / "guides" / "ENV_FLAGS.md"

#: Files allowed to touch ``os.environ`` directly for FoldJet-owned prefixes.
ALLOWED_DIRECT: dict[str, str] = {
    "env.py": "the central registry itself",
    "_envcompat.py": "copies pre-rename FOLDFORGE_* to FOLDJET_* at import time",
    "models/config/runtime.py": "rejects removed FOLDJET_* environment variables",
    "structure/_bg_site/sitecustomize.py": (
        "runs in spawned children before foldjet is imported"
    ),
}

_ENV_CALL_NAMES = frozenset(
    {
        "get_raw",
        "get_str",
        "get_int",
        "get_optional_int",
        "flag_enabled",
        "flag_set",
        "flag_is_one",
        "flag_nonzero",
        "is_present",
        "get_set",
        "set_value",
        "set_default",
    }
)


def _is_owned_var(name: str) -> bool:
    if name in env.FLAGS:
        return True
    return name.startswith(("FOLDJET_", "FOLDFORGE_", "FJ_", "FF_")) or (
        name.startswith("BG") and name.isupper()
    )


def _direct_env_reads(path: Path) -> list[tuple[int, str]]:
    """Find direct ``os.environ`` / ``os.getenv`` accesses to FoldJet vars."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
            arg0 = node.args[0]
            func = node.func
            if (
                isinstance(arg0, ast.Constant)
                and isinstance(arg0.value, str)
                and _is_owned_var(arg0.value)
                and isinstance(func, ast.Attribute)
                and func.attr in {"get", "setdefault", "pop", "getenv"}
            ):
                src_seg = ast.unparse(func)
                if "environ" in src_seg or src_seg.endswith("getenv"):
                    hits.append((node.lineno, arg0.value))
        elif isinstance(node, ast.Subscript):
            sl = node.slice
            if (
                isinstance(sl, ast.Constant)
                and isinstance(sl.value, str)
                and _is_owned_var(sl.value)
                and "environ" in ast.unparse(node.value)
            ):
                hits.append((node.lineno, sl.value))
        elif isinstance(node, ast.Compare) and len(node.comparators) == 1:
            left = node.left
            if (
                isinstance(left, ast.Constant)
                and isinstance(left.value, str)
                and _is_owned_var(left.value)
                and "environ" in ast.unparse(node.comparators[0])
            ):
                hits.append((node.lineno, left.value))
    return hits


def _declared_env_calls(path: Path) -> list[tuple[int, str]]:
    """Find every ``env.<accessor>("NAME")`` call and return ``(lineno, name)``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        (node.lineno, node.args[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _ENV_CALL_NAMES
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ]


def test_no_direct_owned_env_reads_outside_registry() -> None:
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = str(path.relative_to(SRC))
        if rel in ALLOWED_DIRECT:
            continue
        for lineno, var in _direct_env_reads(path):
            violations.append(
                f"{rel}:{lineno}: direct environ access to {var!r} (use foldjet.env)"
            )
    assert not violations, "\n".join(violations)


def test_every_env_accessor_call_is_declared() -> None:
    undeclared: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = str(path.relative_to(SRC))
        if rel == "env.py":
            continue
        for lineno, var in _declared_env_calls(path):
            if var not in env.FLAGS:
                undeclared.append(f"{rel}:{lineno}: {var!r} not in foldjet.env.FLAGS")
    assert not undeclared, "\n".join(undeclared)


def test_env_flags_doc_covers_all_declared_flags() -> None:
    text = DOC.read_text(encoding="utf-8")
    documented = set(re.findall(r"`([A-Z][A-Z0-9_]+)`", text))
    missing = sorted(set(env.FLAGS) - documented)
    assert not missing, f"flags missing from docs/guides/ENV_FLAGS.md: {missing}"


def test_env_accessors_and_undeclared_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(KeyError):
        env.get_str("FOLDJET_NOT_A_REAL_FLAG")

    monkeypatch.delenv("FOLDJET_NATIVE_IO", raising=False)
    assert env.flag_enabled("FOLDJET_NATIVE_IO") is True
    monkeypatch.setenv("FOLDJET_NATIVE_IO", "0")
    assert env.flag_enabled("FOLDJET_NATIVE_IO") is False

    monkeypatch.setenv("FOLDJET_OFF", "writers, sampler")
    assert env.is_off("writers") is True
    assert env.is_off("sampler") is True
    assert env.is_off("overlap") is False

    monkeypatch.setenv("FOLDJET_WRITERS", "7")
    assert env.get_int("FOLDJET_WRITERS") == 7
