"""Public Python entry points for protein design (:mod:`foldjet.models.design`).

Importing this module stays lightweight (no ``torch`` import): heavy model and
structure helpers are imported inside each function on first call, after
validating input paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from foldjet.models.design.shared.registry import describe_models, list_models

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

    from foldjet.models.design.models.mpnn.core import Score
    from foldjet.models.design.models.mpnn.generate import Design
    from foldjet.models.design.shared.structure import Structure

__all__ = [
    "describe_models",
    "list_models",
    "run_design",
    "sample_sequence",
    "score_sequence",
]


def _require_file(path: str | Path, label: str) -> Path:
    resolved = Path(path)
    if not resolved.is_file():
        message = f"{label} not found: {resolved}"
        raise FileNotFoundError(message)
    return resolved


def _as_structure(structure: str | Path | Structure) -> Structure:
    if isinstance(structure, (str, Path)):
        from foldjet.models.design.shared.structure import read_structure

        return read_structure(_require_file(structure, "structure file"))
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

    Args:
        structure: Path to a PDB/mmCIF backbone file or a loaded :class:`Structure`.
        checkpoint: Path to a released ProteinMPNN / LigandMPNN ``.pt`` (or Haiku ``.npz``) checkpoint.
        num: Number of sequences to sample.
        temperature: Sampling temperature (> 0).
        designed_chains: Chain IDs to design (empty tuple designs all chains).
        fixed: Optional boolean mask ``[L]`` of positions held fixed.
        omit: Amino acid letters excluded from sampling (default ``"X"``).
        seed: Random seed for reproducible decoding orders and draws.
        backend: Engine backend (``"triton"``, ``"cuda"``, or ``"pytorch"``).
        device: Torch device string (default ``"cuda"``).
        graph: Capture the autoregressive decode step in a CUDA graph when True.
        precision: ``"bf16"`` or ``"fp32"``.

    Returns:
        A list of ``num`` :class:`Design` objects containing sequences, NLLs, and recovery.

    """
    ckpt = _require_file(checkpoint, "checkpoint file")
    if isinstance(structure, (str, Path)):
        _require_file(structure, "structure file")
    from foldjet.models.design.models.mpnn import core as mpnn_core
    from foldjet.models.design.models.mpnn import generate as mpnn_generate

    loaded = _as_structure(structure)
    model = mpnn_core.load_model(ckpt, backend=backend, device=device)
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
    """Score sequences against a fixed backbone with ProteinMPNN or LigandMPNN.

    Args:
        structure: Path to a PDB/mmCIF backbone file or a loaded :class:`Structure`.
        checkpoint: Path to a released ProteinMPNN / LigandMPNN ``.pt`` (or Haiku ``.npz``) checkpoint.
        sequences: Sequences to score (``None`` scores the backbone's native sequence).
        scored_chains: Chain IDs to include in scoring (empty tuple scores all chains).
        orders: Number of random decoding orders to average over.
        seed: Random seed for decoding orders.
        backend: Engine backend (``"triton"``, ``"cuda"``, or ``"pytorch"``).
        device: Torch device string (default ``"cuda"``).

    Returns:
        A list of :class:`Score` objects, one per input sequence.

    """
    ckpt = _require_file(checkpoint, "checkpoint file")
    if isinstance(structure, (str, Path)):
        _require_file(structure, "structure file")
    from foldjet.models.design.models.mpnn import core as mpnn_core

    loaded = _as_structure(structure)
    model = mpnn_core.load_model(ckpt, backend=backend, device=device)
    return mpnn_core.score(
        model,
        loaded,
        list(sequences) if sequences is not None else None,
        scored_chains=tuple(scored_chains),
        orders=orders,
        seed=seed,
    )


def run_design(*args: str) -> int:
    """Invoke ``foldjet design <args...>`` programmatically.

    Args:
        *args: Command-line arguments forwarded to ``foldjet design`` (e.g. ``"models", "--json"``).

    Returns:
        Process exit code (``0`` on success).

    """
    from foldjet.models.design import cli

    return cli.main(list(args))
