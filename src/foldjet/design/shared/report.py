"""How a design run talks to its user: one stderr line style, one backend-selection line.

Every design model reports on stderr as ``<model>: <message>`` (stdout is for results: JSON, paths), and a model
that runs on engine modules names the backend each of them connected to, before anything is timed::

    apnovo: backends: APNovoDenoiser=cuda (engine apnovo_step kernels + cuBLASLt GEMMs; Triton: none)

The ``Triton:`` field is always there: a Triton kernel in a run is a bug to be seen at once, never a silent fallback.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["backends_line", "say", "say_backends", "summarise"]


def say(model: str, message: str) -> None:
    """One progress / status line on stderr: ``<model>: <message>``."""
    sys.stderr.write(f"{model}: {message}\n")


def backends_line(
    model: str,
    modules: Mapping[str, str],
    *,
    detail: str | None = None,
    triton: str = "none",
) -> str:
    """``<model>: backends: A=cuda, B=pytorch (<detail>; Triton: <triton>)``.

    ``modules``: engine module (or part) -> the backend it connected to. ``triton``: what of the run is Triton, ``"none"``
    for a run without any (the ``torch.compile`` of an experiment is named here too).
    """
    chosen = (
        ", ".join(f"{name}={backend}" for name, backend in modules.items()) or "none"
    )
    reported = any("triton" in str(backend) for backend in modules.values())
    if triton == "none" and reported:
        # never "Triton: none" over a module that reports a Triton backend
        triton = "a module reports a triton backend (see the list)"
    tail = f"{detail}; Triton: {triton}" if detail else f"Triton: {triton}"
    return f"{model}: backends: {chosen} ({tail})"


def summarise(
    parts: Mapping[str, Mapping[str, Mapping[str, object]]],
) -> dict[str, str]:
    """``{part: {module: {"backend": ...}}}`` (what ``apply_plan`` reports) -> ``{part: "cuda x 24, pytorch x 2"}``."""
    out: dict[str, str] = {}
    for part, modules in parts.items():
        counts: dict[str, int] = {}
        for entry in modules.values():
            counts[str(entry["backend"])] = counts.get(str(entry["backend"]), 0) + 1
        out[part] = (
            ", ".join(
                f"{backend} x {count}" for backend, count in sorted(counts.items())
            )
            or "none"
        )
    return out


def say_backends(
    model: str,
    modules: Mapping[str, str],
    *,
    detail: str | None = None,
    triton: str = "none",
) -> None:
    """Print :func:`backends_line` on stderr."""
    sys.stderr.write(backends_line(model, modules, detail=detail, triton=triton) + "\n")
