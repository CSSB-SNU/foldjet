"""Design models on foldjet-engine, organised by capability (docs/guides/DESIGN.md).

The capability is the package; the models are its data, the way the folding families
are rows of :class:`foldjet.modules.dense.spec.DenseSpec`:

* :mod:`~foldjet.design.hallucination` -- binder design by gradient descent on a soft
  sequence (BindCraft, BoltzDesign1, ef2inv). One loop, one loss library, one spec.
* :mod:`~foldjet.design.generation` -- design by diffusion (PXDesign, BoltzGen,
  RFD4-Proteina). One driver, one spec.
* :mod:`~foldjet.design.sequence` -- sequence design (ProteinMPNN, LigandMPNN),
  scored or sampled. One shared core; no spec, because the checkpoint is the model.

Model-specific code lives in its own subpackage (:mod:`~foldjet.design.mpnn`,
:mod:`~foldjet.design.rfd4`, :mod:`~foldjet.design.boltzgen`,
:mod:`~foldjet.design.pxdesign`, :mod:`~foldjet.design.hallucination`,
:mod:`~foldjet.design.af2`). Legacy flat module names remain importable as attributes
of ``foldjet.design`` via :func:`__getattr__`.
"""

from __future__ import annotations

import importlib
from typing import Any

_LEGACY_ALIASES: dict[str, str] = {
    "_prefetch": "foldjet.design.prefetch",
    "bindcraft": "foldjet.design.hallucination.bindcraft",
    "bindcraft2": "foldjet.design.hallucination.bindcraft2",
    "boltzdesign": "foldjet.design.hallucination.boltzdesign",
    "ef2inv": "foldjet.design.hallucination.ef2inv",
    "ef2inv_static": "foldjet.design.hallucination.ef2inv_static",
    "mpnn_batch": "foldjet.design.mpnn.batch",
    "mpnn_data": "foldjet.design.mpnn.data",
    "mpnn_fast": "foldjet.design.mpnn.fast",
    "mpnn_generate": "foldjet.design.mpnn.generate",
    "mpnn_run": "foldjet.design.mpnn.run",
    "mpnn_train": "foldjet.design.mpnn.train",
    "rfd4_ae_train": "foldjet.design.rfd4.ae_train",
    "rfd4_data": "foldjet.design.rfd4.data",
    "rfd4_optim": "foldjet.design.training.optim",
    "rfd4_overlap": "foldjet.design.rfd4.overlap",
    "rfd4_sampler": "foldjet.design.rfd4.sampler",
    "rfd4_train": "foldjet.design.rfd4.train",
    "boltzgen_data": "foldjet.design.boltzgen.data",
    "boltzgen_step": "foldjet.design.boltzgen.step",
    "boltzgen_train": "foldjet.design.boltzgen.train",
    "pxdesign_data": "foldjet.design.pxdesign.data",
    "pxdesign_pad": "foldjet.design.pxdesign.pad",
    "pxdesign_train": "foldjet.design.pxdesign.train",
}


def __getattr__(name: str) -> Any:
    target = _LEGACY_ALIASES.get(name)
    if target is not None:
        return importlib.import_module(target)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
