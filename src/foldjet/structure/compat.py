"""Unified entry point for FoldJet's native structure compatibility adapters.

Upstream design packages (RFD4-Proteina, BoltzGen, PXDesign) import ``atomworks``,
``biotite``, and ``gemmi`` by name. All three are served from FoldJet's single native
C++ structure core (:mod:`foldjet.structure`) through this unified interface.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator
from typing import Literal

__all__ = ["install", "native_context", "real_packages_loaded"]

FOREIGN_PREFIXES = ("atomworks", "biotite", "gemmi")


def install(model: Literal["rfd4", "boltzgen", "pxdesign"]) -> None:
    """Install the native structure adapter for ``model`` (idempotent)."""
    if model == "rfd4":
        from foldjet.structure import aw_compat  # noqa: PLC0415

        aw_compat.install()
    elif model == "boltzgen":
        from foldjet.structure import bg_compat  # noqa: PLC0415

        bg_compat.install()
    elif model == "pxdesign":
        from foldjet.structure import px_compat  # noqa: PLC0415

        px_compat.install()
    else:
        msg = f"unknown structure compat model: {model!r}"
        raise ValueError(msg)


@contextlib.contextmanager
def native_context(model: Literal["rfd4", "boltzgen", "pxdesign"]) -> Iterator[None]:
    """Context manager entering the native structure adapter for ``model``."""
    if model == "pxdesign":
        from foldjet.structure import px_compat  # noqa: PLC0415

        with px_compat.installed():
            yield
        return
    install(model)
    yield


def real_packages_loaded() -> list[str]:
    """Return any real (non-FoldJet-native) ``atomworks``/``biotite``/``gemmi`` modules in ``sys.modules``."""
    real: list[str] = []
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        top = name.split(".", 1)[0]
        if top not in FOREIGN_PREFIXES:
            continue
        if (
            getattr(mod, "__fj_native__", False)
            or getattr(mod, "__px_compat__", False)
            or getattr(mod, "__bg_compat__", False)
        ):
            continue
        real.append(name)
    return sorted(real)
