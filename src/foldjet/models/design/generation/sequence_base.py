"""The shared base of the sequence designers: ProteinMPNN, LigandMPNN, ESM-IF1 and ESM3.

These four draw residues from per-position distributions, in batches padded to the design bucket, with one seeded stream
per sample and one temperature, and write the sequences out. That is written once here:

* the **bucket** (:data:`BUCKET`, :func:`round_up`: the one rounding ProteinMPNN's, ESM-IF1's and ESM3's padding use);
* the **temperature** check (:func:`require_positive_temperature`) and the **seeded streams** every sample draws from
  (:func:`sample_streams`, the same function as the structure generators': sample ``i`` is a function of ``(seed, i)``);
* the **FASTA** writer (:func:`fasta_text`: ``>header`` / sequence records, one place for the byte layout);
* the **backend line** (:func:`announce_backend`): ``<model>: backends: ...; Triton: none`` for the models that run engine
  modules. The MPNN family's backend *choice* stays in :mod:`foldjet.models.design.shared.mpnn_backend`; this only says it.

What a model still supplies: its network and decoding step (the captured graph body), its header text, and how a design
is read back from the card. To add a model: pad with :func:`round_up`, draw from :func:`sample_streams` /
:func:`foldjet.runtime.utils.seed.sample_gumbel`, write sequences with :func:`fasta_text`, say the backend with
:func:`announce_backend`.
"""

from __future__ import annotations

import csv
import os
from typing import TYPE_CHECKING

from foldjet.models.design.generation.sampler_base import (
    BUCKET,
    announce_backends,
    round_up,
    sample_streams,
    tight_rows,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path
    from typing import IO

    import numpy as np

__all__ = [
    "BUCKET",
    "SummaryTable",
    "announce_backend",
    "chain_fasta",
    "fasta_text",
    "reader_workers",
    "require_positive_temperature",
    "round_up",
    "sample_streams",
    "tight_rows",
]


def require_positive_temperature(
    temperature: float, *, name: str | None = None
) -> None:
    """Raise ``ValueError`` unless ``temperature > 0`` (sampling from ``softmax(logits / T)`` needs it); ``name`` prefixes the message."""
    if temperature <= 0:
        prefix = f"{name}: " if name else ""
        message = f"{prefix}temperature {temperature}: the original's sampling needs a positive one"
        raise ValueError(message)


def fasta_text(records: Iterable[tuple[str, str]]) -> str:
    r"""``(header, sequence)`` records as FASTA: ``>header`` and the sequence on the next line, every line ending in ``\\n``."""
    return "".join(f">{header}\n{sequence}\n" for header, sequence in records)


def announce_backend(
    model: str, parts: dict[str, str], *, detail: str, triton_detail: str | None = None
) -> None:
    """``<model>: backends: part=backend (<detail>; Triton: ...)`` once per command; ``parts``: engine module -> backend."""
    announce_backends(model, parts, detail=detail, triton_detail=triton_detail)


def chain_fasta(
    chain_index: np.ndarray,
    native: str,
    designs: Iterable[tuple[str, str]],
    *,
    native_header: str,
) -> str:
    """The FASTA of one backbone's designs, chains split by ``/`` as the originals write them.

    ``chain_index`` is the structure's per-residue chain number, ``native`` its own sequence (record 0, headed
    ``native_header``) and ``designs`` the ``(header, sequence)`` pairs after it. One place for the layout ProteinMPNN,
    LigandMPNN and Caliby share; each model supplies only its header text (score / energy).
    """
    import numpy as np

    breaks = np.flatnonzero(np.diff(chain_index)) + 1

    def chained(sequence: str) -> str:
        parts, start = [], 0
        for stop in (*breaks, len(sequence)):
            parts.append(sequence[start:stop])
            start = stop
        return "/".join(parts)

    return fasta_text(
        [
            (native_header, chained(native)),
            *((header, chained(sequence)) for header, sequence in designs),
        ]
    )


class SummaryTable:
    """``summary.tsv``, written row by row so an interrupted run leaves what it finished (the MPNN family's and Caliby's one table)."""

    def __init__(self, path: Path, columns: tuple[str, ...], *, append: bool) -> None:
        fresh = not (append and path.exists() and path.stat().st_size)
        self.file = path.open("a" if append else "w", newline="")
        self.writer = csv.DictWriter(
            self.file, columns, delimiter="\t", restval="", extrasaction="ignore"
        )
        if fresh:
            self.writer.writeheader()
        self.rows = 0

    def add(self, row: dict[str, object]) -> None:
        self.writer.writerow(row)
        self.file.flush()
        self.rows += 1

    def close(self) -> None:
        self.file.close()


def run_record(
    *,
    model: str,
    backend: str,
    backbones: int,
    done: int,
    failed: int,
    skipped: int,
    out_dir: Path,
    summary: IO[str],
    wall: float,
    loaded: float,
    settings: dict[str, object] | None,
    middle: dict[str, object] | None = None,
    tail: dict[str, object] | None = None,
) -> dict[str, object]:
    """The run summary the ``sample`` / ``score`` commands print (one JSON line): the keys of every sequence-design run, in one order.

    ``middle`` (the sampling plan) goes after ``skipped``, ``tail`` (the model's own timing block) after ``seconds_per_backbone``, and the
    ``mpnn_settings`` record last when there is one.
    """
    return {
        "model": model,
        "backend": backend,
        "backbones": backbones,
        "done": done,
        "failed": failed,
        "skipped": skipped,
        **(middle or {}),
        "out_dir": str(out_dir),
        "summary": str(summary.name),
        "seconds": round(wall, 3),
        "model_load_seconds": round(loaded, 3),
        "seconds_per_backbone": round(wall / max(1, done + failed), 4),
        **(tail or {}),
        **({"mpnn_settings": settings} if settings is not None else {}),
    }


def reader_workers(asked: int, *, most: int = 8) -> int:
    """``--read-workers``: 0 means half the cores this process may use, at least 2 and at most ``most``."""
    if asked:
        return asked
    usable = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 4)
    )
    return min(most, max(2, usable // 2))
