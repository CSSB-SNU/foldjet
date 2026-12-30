"""Binder design by hallucination: one loop, one loss library, three programs.

BindCraft, BoltzDesign1 and ef2inv all descend a loss built from a predictor's
distogram and confidence heads into a continuous sequence. The procedure is
:mod:`~foldjet.models.design.hallucination.loop`, the terms are
:mod:`~foldjet.models.design.hallucination.losses`, and what separates the three is
:mod:`~foldjet.models.design.hallucination.spec` -- a row each, reached by
:func:`spec_for`, exactly as the folding families are rows of
:class:`foldjet.models.modules.dense.spec.DenseSpec`.

    from foldjet.models.design.hallucination import Hallucination, spec_for

    loop = Hallucination(model, feats, spec=spec_for("bindcraft"), ...)
    trajectory = loop.run()

A step is small work at a fixed shape repeated a hundred and fifty times, so the loop
can also hand the whole step to a CUDA graph
(:mod:`~foldjet.models.design.hallucination.graph`): ``loop.capture(stage, values)`` once,
and every later step of that shape is a replay.

Each model's own module holds what is genuinely its own: BindCraft's
``settings_advanced`` reader and trajectory verdict (:mod:`foldjet.models.design.hallucination.bindcraft`),
BoltzDesign1's and ef2inv's engine connectors
(:mod:`foldjet.models.design.hallucination.boltzdesign`, :mod:`foldjet.models.design.hallucination.ef2inv`).
"""

from foldjet.models.design.hallucination.graph import CapturedStep, capture_step
from foldjet.models.design.hallucination.loop import (
    Hallucination,
    StepRecord,
    Trajectory,
    initial_sequence,
    norm_seq_grad,
    sequence_bias,
    soft_sequence,
    stage_trajectory,
)
from foldjet.models.design.hallucination.losses import (
    Layout,
    binder_losses,
    offset_from_residue_index,
    weighted_total,
)
from foldjet.models.design.hallucination.spec import (
    BINDCRAFT,
    BINDCRAFT2,
    BOLTZDESIGN1,
    EF2INV,
    MODELS,
    SPECS,
    ContactSpec,
    HallucinationSpec,
    Stage,
    StepValues,
    spec_for,
)

__all__ = [
    "BINDCRAFT",
    "BINDCRAFT2",
    "BOLTZDESIGN1",
    "EF2INV",
    "MODELS",
    "SPECS",
    "CapturedStep",
    "ContactSpec",
    "Hallucination",
    "HallucinationSpec",
    "Layout",
    "Stage",
    "StepRecord",
    "StepValues",
    "Trajectory",
    "binder_losses",
    "capture_step",
    "initial_sequence",
    "norm_seq_grad",
    "offset_from_residue_index",
    "sequence_bias",
    "soft_sequence",
    "spec_for",
    "stage_trajectory",
    "weighted_total",
]
