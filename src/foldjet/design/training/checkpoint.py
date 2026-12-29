"""``last.pt``: write and resume (model, step, config, plus what the trainer adds)."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from pathlib import Path


def save(
    path: Path, model: torch.nn.Module, step: int, config: object, **extra: object
) -> None:
    """Write the model, ``extra`` (ema, optimizer, ...), step and config."""
    state = {"model": model.state_dict(), **extra, "step": step}
    torch.save(state | {"config": asdict(config)}, path)  # type: ignore[call-overload]


def load(path: Path | str, model: torch.nn.Module) -> dict:
    """Load the ``"model"`` of a trainer checkpoint ``path`` into ``model``; return the state."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return state


def resume(path: Path, model: torch.nn.Module, *, enabled: bool = True) -> dict | None:
    """Load ``path`` into ``model`` when it exists; return the state or ``None``."""
    if not (enabled and path.is_file()):
        return None
    return load(path, model)
