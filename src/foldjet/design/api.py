"""Public Python entry points for protein design (:mod:`foldjet.design`).

Importing this module stays lightweight (no ``torch`` import): heavy model and
structure helpers are imported inside each function on first call.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from foldjet.design.shared.registry import describe_models, list_models

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

    from foldjet.design.models.mpnn.core import Score
    from foldjet.design.models.mpnn.generate import Design
    from foldjet.design.shared.structure import Structure

__all__ = [
    "describe_models",
    "list_models",
    "run_design",
    "sample_sequence",
    "score_sequence",
]


def _as_structure(structure: str | Path | Structure) -> Structure:
    if isinstance(structure, (str, Path)):
        from foldjet.design.shared.structure import read_structure

        return read_structure(Path(structure))
    return structure


def sample_sequence(
    structure: str | Path | Structure,
    checkpoint: str | Path,
    *,
    num: int = 1,
    temperature: float = 0.1,
    designed_chains: Sequence[str] = (),
    fixed: np.ndarray | None = None,
    omit: str = "X",
    seed: int = 0,
    backend: str = "triton",
    device: str = "cuda",
    graph: bool = True,
    precision: str = "bf16",
) -> list[Design]:
    """Sample fixed-backbone sequences with ProteinMPNN or LigandMPNN.

    ``structure`` may be a PDB/mmCIF path or a loaded :class:`Structure`;
    ``checkpoint`` is a released ProteinMPNN / LigandMPNN ``.pt`` (or Haiku ``.npz``) file.
    """
    from foldjet.design.models.mpnn import core as mpnn_core
    from foldjet.design.models.mpnn import generate as mpnn_generate

    loaded = _as_structure(structure)
    model = mpnn_core.load_model(checkpoint, backend=backend, device=device)
    return mpnn_generate.generate(
        model,
        loaded,
        sequences=num,
        temperature=temperature,
        designed_chains=tuple(designed_chains),
        fixed=fixed,
        omit=omit,
        seed=seed,
        graph=graph,
        precision=precision,
    )


def score_sequence(
    structure: str | Path | Structure,
    checkpoint: str | Path,
    *,
    sequences: Sequence[str] | None = None,
    scored_chains: Sequence[str] = (),
    orders: int = 1,
    seed: int = 0,
    backend: str = "triton",
    device: str = "cuda",
) -> list[Score]:
    """Score sequences (default: the backbone's own sequence) with ProteinMPNN or LigandMPNN."""
    from foldjet.design.models.mpnn import core as mpnn_core

    loaded = _as_structure(structure)
    model = mpnn_core.load_model(checkpoint, backend=backend, device=device)
    return mpnn_core.score(
        model,
        loaded,
        list(sequences) if sequences is not None else None,
        scored_chains=tuple(scored_chains),
        orders=orders,
        seed=seed,
    )


def run_design(*args: str) -> int:
    """Invoke ``foldjet design <args...>`` programmatically and return its exit code."""
    from foldjet.design import cli

    return cli.main(list(args))
