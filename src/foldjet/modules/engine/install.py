"""Gives a loaded model's engine modules their backends.

FoldJet's graph holds engine classes as its own modules, so installing is only: apply the backend plan to every engine op module
(per class, with the guard that implements ``engine.unsupported``), and record what was chosen. The graph already holds the engine classes, so no
module is converted or wrapped.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

from foldjet.modules.engine.backends import BackendPlan
from foldjet.modules.engine.policy import apply_plan

if TYPE_CHECKING:
    from collections.abc import Collection

    import torch
    from torch import nn


@contextlib.contextmanager
def skip_engine_init():
    """Engine modules built while this is active keep their uninitialised weights (a load fills every one of them straight away; the
    truncated-normal initialiser (SciPy) it would run first costs ~40 ms per matrix). ``torch.nn.Linear``'s own Kaiming draw is skipped
    too (~2,700 matrices, ~1.4 s on the CPU); the strict load then fills every parameter."""
    from foldjet_engine.modules import primitives
    from torch import nn

    original = primitives.InitType.apply
    linear_reset = nn.Linear.reset_parameters
    primitives.InitType.apply = lambda _self, _data: None  # pyright: ignore[reportAttributeAccessIssue]  # patched for the duration
    nn.Linear.reset_parameters = lambda _self: None  # pyright: ignore[reportAttributeAccessIssue]  # patched for the duration
    try:
        yield
    finally:
        primitives.InitType.apply = original
        nn.Linear.reset_parameters = linear_reset


def install_engine(
    model: nn.Module,
    device: str | torch.device,
    *,
    modules: bool = True,
    skip: Collection[str] = (),
    plan: BackendPlan | None = None,
) -> nn.Module:
    """Apply ``plan`` (default: ``miniworld`` everywhere) to ``model``'s engine modules.

    ``modules=False`` (a CPU load, ``engine.skip`` containing ``engine_modules``) puts every module on ``pytorch``. The model's load report
    gets the plan and the per-module choices (``engine_backends``). The dense sampler glue (``AugmentNoise`` / ``AlignEuler``,
    ``models/sampler_graph.py``) is wired: ``foldjet_sampler_glue`` and ``foldjet_sampler_ops`` (the pooling) are True, and each call falls back to the torch ops by itself where the
    module's ``unsupported`` is not None. Training switches only the glue off per module (``train/prepare.py``)."""
    import torch as _torch

    plan = BackendPlan.make() if plan is None else plan
    if not modules or "engine_modules" in set(skip):
        plan = BackendPlan.make("pytorch", None, plan.unsupported)
    choices = apply_plan(model, plan, _torch.device(device))
    # the same plan for engine modules loaded later beside the model (the ESMFold2 language-model tower: models/io/language.py)
    model.foldjet_backend_plan = plan  # pyright: ignore[reportArgumentType]  # plain attribute
    # atom-encoder pooling (PoolAtoms, differentiable since engine 2.5.3)
    model.foldjet_sampler_ops = True  # pyright: ignore[reportArgumentType]  # plain attribute
    # sampler rigid-motion glue (inference only)
    model.foldjet_sampler_glue = True  # pyright: ignore[reportArgumentType]  # plain attribute
    report: dict[str, Any] = getattr(model, "foldjet_load_report", {})
    report["engine_backends"] = {"plan": plan.report(), "modules": choices}
    model.foldjet_load_report = report  # pyright: ignore[reportArgumentType]  # plain attribute
    return model
