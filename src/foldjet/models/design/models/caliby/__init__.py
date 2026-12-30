"""Caliby: structure-conditioned sequence design with a Potts model (Shuai et al.), natively.

The network is an MPNN (the engine's :class:`~foldjet_engine.modules.mpnn.module.MPNNEncoder`, its message / transition modules) that does not
decode a sequence: it writes a Potts model (fields ``h``, couplings ``J``) over the residue graph, and the sequences are drawn from that
model by a discrete-Langevin sampler. See :mod:`foldjet.models.design.models.caliby.core` (network, Potts parameters, weights),
:mod:`foldjet.models.design.models.caliby.sampler` (energy, LCP penalty, the DLMC sweep as one CUDA graph) and :mod:`foldjet.models.design.models.caliby.generate`.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any


def __getattr__(name: str) -> Any:
    """Resolve a name of :mod:`foldjet.models.design.models.caliby.generate`, importing it (and torch) on first use; submodules are the import system's."""
    if (
        name != "generate"
        and not name.startswith("__")
        and importlib.util.find_spec(f"{__name__}.{name}") is not None
    ):
        raise AttributeError(name)
    module = importlib.import_module(f"{__name__}.generate")
    if name == "generate":
        return module
    return getattr(module, name)
