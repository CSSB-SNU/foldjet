"""ProteinMPNN / LigandMPNN design package."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any


def __getattr__(name: str) -> Any:
    """Resolve a name of :mod:`foldjet.models.design.models.mpnn.core`, importing it (and torch) on first use.

    A submodule (``from foldjet.models.design.models.mpnn import settings``) is the import system's:
    ``core`` imports torch, which the command line's ``--help`` must not load.
    """
    if (
        name != "core"
        and not name.startswith("__")
        and importlib.util.find_spec(f"{__name__}.{name}") is not None
    ):
        raise AttributeError(name)
    core = importlib.import_module(f"{__name__}.core")
    if name == "core":
        return core
    return getattr(core, name)
