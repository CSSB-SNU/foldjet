"""Protein design on FoldJet (:mod:`foldjet.design`).

Public Python entry points (:func:`list_models`, :func:`describe_models`,
:func:`sample_sequence`, :func:`score_sequence`, :func:`run_design`) are loaded lazily
so ``import foldjet.design`` stays lightweight and does not import ``torch``.

See ``docs/guides/DESIGN-QUICKSTART.md`` for CLI and Python examples.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from foldjet.design.api import (
        describe_models,
        list_models,
        run_design,
        sample_sequence,
        score_sequence,
    )

_PUBLIC_API: dict[str, str] = {
    "describe_models": "foldjet.design.api",
    "list_models": "foldjet.design.api",
    "run_design": "foldjet.design.api",
    "sample_sequence": "foldjet.design.api",
    "score_sequence": "foldjet.design.api",
}

__all__ = [
    "describe_models",
    "list_models",
    "run_design",
    "sample_sequence",
    "score_sequence",
]

_LEGACY_ALIASES: dict[str, str] = {
    "bindcraft": "foldjet.design.hallucination.bindcraft",
    "bindcraft2": "foldjet.design.hallucination.bindcraft2",
    "boltzdesign": "foldjet.design.hallucination.boltzdesign",
    "ef2inv": "foldjet.design.hallucination.ef2inv",
    "ef2inv_static": "foldjet.design.hallucination.ef2inv_static",
    "mpnn_batch": "foldjet.design.models.mpnn.batch",
    "mpnn_data": "foldjet.design.models.mpnn.data",
    "mpnn_fast": "foldjet.design.models.mpnn.fast",
    "mpnn_generate": "foldjet.design.models.mpnn.generate",
    "mpnn_run": "foldjet.design.models.mpnn.run",
    "mpnn_train": "foldjet.design.models.mpnn.train",
    "rfd4_ae_train": "foldjet.design.models.rfd4.ae_train",
    "rfd4_data": "foldjet.design.models.rfd4.data",
    "rfd4_optim": "foldjet.design.training.optim",
    "rfd4_overlap": "foldjet.design.models.rfd4.overlap",
    "rfd4_sampler": "foldjet.design.models.rfd4.sampler",
    "rfd4_train": "foldjet.design.models.rfd4.train",
    "boltzgen_data": "foldjet.design.models.boltzgen.data",
    "boltzgen_step": "foldjet.design.models.boltzgen.step",
    "boltzgen_train": "foldjet.design.models.boltzgen.train",
    "pxdesign_data": "foldjet.design.models.pxdesign.data",
    "pxdesign_pad": "foldjet.design.models.pxdesign.pad",
    "pxdesign_train": "foldjet.design.models.pxdesign.train",
}


def __getattr__(name: str) -> Any:
    public = _PUBLIC_API.get(name)
    if public is not None:
        value = getattr(importlib.import_module(public), name)
        globals()[name] = value
        return value
    target = _LEGACY_ALIASES.get(name)
    if target is not None:
        return importlib.import_module(target)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
