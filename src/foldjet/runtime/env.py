"""Minimal bootstrap environment variables for FoldJet.

All runtime, I/O, path, and design settings live in :mod:`foldjet.config`
(``~/.config/foldjet/config.toml`` or :func:`foldjet.config.scoped_config`).
Only process-bootstrap variables that must be read before config loading or
passed across ``fork``/``spawn`` child boundaries are declared here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EnvFlag:
    """Metadata for a single bootstrap environment variable."""

    name: str
    kind: str
    default: Any
    owner: str
    description: str


_FLAG_LIST: tuple[EnvFlag, ...] = (
    EnvFlag(
        "FOLDJET_CONFIG",
        "path",
        "~/.config/foldjet/config.toml",
        "config",
        "Optional path to a FoldJet TOML configuration file.",
    ),
    EnvFlag(
        "FOLDJET_HOME",
        "path",
        "~/.cache/foldjet",
        "paths",
        "Base cache directory bootstrap override (like HF_HOME).",
    ),
    EnvFlag(
        name="FOLDJET_BG_COMPAT",
        kind="bool",
        default=False,
        owner="structure/bg_compat",
        description="Internal: native BoltzGen stand-ins in spawned children.",
    ),
    EnvFlag(
        name="FOLDJET_BG_BLOCK",
        kind="bool",
        default=False,
        owner="structure/bg_compat",
        description="Internal: block real biotite/gemmi_ext in spawned children.",
    ),
)

FLAGS: dict[str, EnvFlag] = {flag.name: flag for flag in _FLAG_LIST}


def _check_declared(name: str) -> EnvFlag:
    flag = FLAGS.get(name)
    if flag is None:
        msg = f"Undeclared FoldJet env var: {name!r} (use foldjet.config)"
        raise KeyError(msg)
    return flag


def get_raw(name: str) -> str | None:
    """Return the raw environment string if set and non-empty, else None."""
    _check_declared(name)
    return os.environ.get(name) or None


def set_value(name: str, value: str) -> None:
    """Set a declared bootstrap environment variable."""
    _check_declared(name)
    os.environ[name] = value


def set_default(name: str, value: str) -> None:
    """Set a declared bootstrap environment variable only if unset."""
    _check_declared(name)
    os.environ.setdefault(name, value)
