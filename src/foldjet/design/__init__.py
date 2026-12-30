"""Design models on foldjet-engine, organised by capability (docs/guides/DESIGN.md).

The capability is the package; the models are its data, the way the folding families
are rows of :class:`foldjet.modules.dense.spec.DenseSpec`:

* :mod:`~foldjet.design.hallucination` -- binder design by gradient descent on a soft
  sequence (BindCraft, BoltzDesign1, ef2inv). One loop, one loss library, one spec.
* :mod:`~foldjet.design.generation` -- design by diffusion (PXDesign, BoltzGen,
  RFD4-Proteina). One driver, one spec.
* :mod:`~foldjet.design.sequence` -- sequence design (ProteinMPNN, LigandMPNN),
  scored or sampled. One shared core; no spec, because the checkpoint is the model.

Seven packages, and nothing loose beside them:

* the three capabilities above, plus :mod:`~foldjet.design.training`, the one
  training loop they share;
* :mod:`~foldjet.design.models` -- one subpackage per model, holding only what is
  that model's own (``af2``, ``apnovo``, ``boltzgen``, ``caliby``, ``esm3``,
  ``esmif1``, ``genie3``, ``mpnn``, ``pxdesign``, ``rfd4``);
* :mod:`~foldjet.design.shared` -- what they all use: the engine connector, the
  design inputs, graph capture, start-up, and what a run reports;
* :mod:`~foldjet.design.cli` -- the ``foldjet design`` command group and its
  options.

Legacy flat module names remain importable as attributes of ``foldjet.design``
via :func:`__getattr__`.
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
    "_prefetch": "foldjet.design.shared.prefetch",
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
