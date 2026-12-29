"""``foldjet design generate apnovo`` with RANDOM-INITIALISED parameters (no real
weights; memory does not depend on their values), so the peak GPU memory of a
run can be measured on any card: the run prints ``apnovo: noise: ... peak memory X GiB
allocated`` itself (``--noise auto|ahead|single`` after the ``--``).

usage: apnovo_memory.py [foldjet design generate apnovo ... --accept-terms --weights
ANYDIR ...]   (the command line of the real command, run with random weights)
"""

from __future__ import annotations

import sys

import torch

from foldjet.design.models.apnovo import generate


@torch.no_grad()
def _random_parameters(model: torch.nn.Module, flat: object) -> list[str]:
    generator = torch.Generator().manual_seed(0)
    for p in model.parameters():
        p.copy_(
            torch.randn(p.shape, generator=generator)
            * (0.5 / max(p.shape[-1], 1) ** 0.5 if p.dim() == 2 else 0.05)
        )
    return []


import os

_load = generate.load_model
_backend = os.environ.get("APNOVO_MEMORY_BACKEND")
if (
    _backend
):  # a card the engine step kernels are not built for (A5000: sm86): the reference ops
    generate.load_model = lambda weights, *, device, backend="cuda", compile_=False: (
        _load(weights, device=device, backend=_backend, compile_=compile_)
    )  # type: ignore[assignment]
generate.read_checkpoint = lambda root: {}  # type: ignore[assignment]
generate.load_flax_params = _random_parameters  # type: ignore[assignment]

from foldjet.cli import console

sys.exit(console())
