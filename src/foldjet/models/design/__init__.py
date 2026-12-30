"""Protein design on FoldJet (:mod:`foldjet.models.design`).

Public Python entry points (:func:`list_models`, :func:`describe_models`,
:func:`sample_sequence`, :func:`score_sequence`, :func:`run_design`) are loaded lazily
so ``import foldjet.models.design`` stays lightweight and does not import ``torch``.

See ``docs/guides/DESIGN-QUICKSTART.md`` for CLI and Python examples.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from foldjet.models.design.api import (
        describe_models,
        list_models,
        run_design,
        sample_sequence,
        score_sequence,
    )

_PUBLIC_API: dict[str, str] = {
    "describe_models": "foldjet.models.design.api",
    "list_models": "foldjet.models.design.api",
    "run_design": "foldjet.models.design.api",
    "sample_sequence": "foldjet.models.design.api",
    "score_sequence": "foldjet.models.design.api",
}

__all__ = [
    "describe_models",
    "list_models",
    "run_design",
    "sample_sequence",
    "score_sequence",
]

_LEGACY_ALIASES: dict[str, str] = {
    "bindcraft": "foldjet.models.design.hallucination.bindcraft",
    "bindcraft2": "foldjet.models.design.hallucination.bindcraft2",
    "boltzdesign": "foldjet.models.design.hallucination.boltzdesign",
    "ef2inv": "foldjet.models.design.hallucination.ef2inv",
    "ef2inv_static": "foldjet.models.design.hallucination.ef2inv_static",
    "mpnn_batch": "foldjet.models.design.models.mpnn.batch",
    "mpnn_data": "foldjet.models.design.models.mpnn.data",
    "mpnn_fast": "foldjet.models.design.models.mpnn.fast",
    "mpnn_generate": "foldjet.models.design.models.mpnn.generate",
    "mpnn_run": "foldjet.models.design.models.mpnn.run",
    "mpnn_train": "foldjet.models.design.models.mpnn.train",
    "rfd4_ae_train": "foldjet.models.design.models.rfd4.ae_train",
    "rfd4_data": "foldjet.models.design.models.rfd4.data",
    "rfd4_optim": "foldjet.train.design.optim",
    "rfd4_overlap": "foldjet.models.design.models.rfd4.overlap",
    "rfd4_sampler": "foldjet.models.design.models.rfd4.sampler",
    "rfd4_train": "foldjet.models.design.models.rfd4.train",
    "boltzgen_data": "foldjet.models.design.models.boltzgen.data",
    "boltzgen_step": "foldjet.models.design.models.boltzgen.step",
    "boltzgen_train": "foldjet.models.design.models.boltzgen.train",
    "pxdesign_data": "foldjet.models.design.models.pxdesign.data",
    "pxdesign_pad": "foldjet.models.design.models.pxdesign.pad",
    "pxdesign_train": "foldjet.models.design.models.pxdesign.train",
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
