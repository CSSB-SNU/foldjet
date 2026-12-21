"""The shared base of the sequence designers: ProteinMPNN, LigandMPNN, ESM-IF1 and ESM3.

These four draw residues from per-position distributions, in batches padded to the design bucket, with one seeded stream
per sample and one temperature, and write the sequences out. That is written once here:

* the **bucket** (:data:`BUCKET`, :func:`round_up`: the one rounding ProteinMPNN's, ESM-IF1's and ESM3's padding use);
* the **temperature** check (:func:`require_positive_temperature`) and the **seeded streams** every sample draws from
  (:func:`sample_streams`, the same function as the structure generators': sample ``i`` is a function of ``(seed, i)``);
* the **FASTA** writer (:func:`fasta_text`: ``>header`` / sequence records, one place for the byte layout);
* the **backend line** (:func:`announce_backend`): ``<model>: backends: ...; Triton: none`` for the models that run engine
  modules. The MPNN family's backend *choice* stays in :mod:`foldjet.design.mpnn_backend`; this only says it.

What a model still supplies: its network and decoding step (the captured graph body), its header text, and how a design
is read back from the card. To add a model: pad with :func:`round_up`, draw from :func:`sample_streams` /
:func:`foldjet.utils.seed.sample_gumbel`, write sequences with :func:`fasta_text`, say the backend with
:func:`announce_backend`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from foldjet.design.generation.sampler_base import BUCKET, announce_backends, round_up, sample_streams

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
    "BUCKET",
    "announce_backend",
    "fasta_text",
    "require_positive_temperature",
    "round_up",
    "sample_streams",
]


def require_positive_temperature(temperature: float, *, name: str | None = None) -> None:
    """Raise ``ValueError`` unless ``temperature > 0`` (sampling from ``softmax(logits / T)`` needs it); ``name`` prefixes the message."""
    if temperature <= 0:
        prefix = f"{name}: " if name else ""
        message = f"{prefix}temperature {temperature}: the original's sampling needs a positive one"
        raise ValueError(message)


def fasta_text(records: Iterable[tuple[str, str]]) -> str:
    """``(header, sequence)`` records as FASTA: ``>header`` and the sequence on the next line, every line ending in ``\\n``."""
    return "".join(f">{header}\n{sequence}\n" for header, sequence in records)


def announce_backend(model: str, parts: dict[str, str], *, detail: str, triton_detail: str | None = None) -> None:
    """``<model>: backends: part=backend (<detail>; Triton: ...)`` once per command; ``parts``: engine module -> backend."""
    announce_backends(model, parts, detail=detail, triton_detail=triton_detail)
