"""BoltzGen binder-design package (inference, denoiser step, training)."""

from __future__ import annotations

import importlib
from typing import Any


def __getattr__(name: str) -> Any:
    core = importlib.import_module(f"{__name__}.core")
    if name == "core":
        return core
    return getattr(core, name)
