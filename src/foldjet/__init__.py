"""FoldJet — many structure predictors, one environment.

FoldJet is a *terminal* repo in a two-layer stack: foldjet-engine holds the
fused kernels and the modules that wrap them (since 2.4.2 no architecture, diffusion
or checkpoint adapters: those are ``foldjet.diffusion`` / ``blocks`` / ``layers`` /
``checkpoints``); the full models are assembled here. Nothing in this package should
define an op or a general-purpose block — if you are writing one, it belongs in the
engine. The point of the repo is that AF3, Boltz-2, Chai-1, Protenix, ESMFold2 and
OpenDDE run off *one* set of blocks and one set of kernels, so a change to a
triangle multiplication is a change to all of them at once.
"""

import os
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

# Kernel launch diagnostics of the engine's C++ code ("ln_vg_kernel<3,1>: ...
# blocks/SM") are for developers; set TORCH_CPP_LOG_LEVEL=WARNING to see them. The
# level is read when torch is imported, so this applies when foldjet is imported
# first (after `import torch`, set it yourself).
os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")

try:
    __version__ = version("foldjet")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"

# first: the pre-rename FOLDFORGE_* environment names (copied to FOLDJET_*)
# first: the allocator default (expandable segments) before anything touches CUDA
from foldjet import (
    _envcompat,  # noqa: F401
    allocator,  # noqa: F401
)
from foldjet.errors import (
    ConcurrentCallError,
    FoldJetError,
    InputError,
    ModelClosedError,
    TrunkStateError,
    WeightsNotFoundError,
)
from foldjet.models import describe, get_model, known_models, load, registered_models
from foldjet.models.checkpoints import available, resolve
from foldjet.models.config import Config

if TYPE_CHECKING:
    from foldjet.api import Predictor, load_model, predict
    from foldjet.batch import BatchResult, predict_batch
    from foldjet.inputs import Inputs, load_inputs, protein
    from foldjet.prediction import Prediction
    from foldjet.result import PredictionResult
    from foldjet.stages import TrunkState

_LAZY = {
    "Inputs": "foldjet.inputs",
    "load_inputs": "foldjet.inputs",
    "protein": "foldjet.inputs",
    "Predictor": "foldjet.api",
    "load_model": "foldjet.api",
    "predict": "foldjet.api",
    "predict_batch": "foldjet.batch",
    "BatchResult": "foldjet.batch",
    "Prediction": "foldjet.prediction",
    "PredictionResult": "foldjet.result",
    "TrunkState": "foldjet.stages",
}

__all__ = [
    "BatchResult",
    "ConcurrentCallError",
    "Config",
    "FoldJetError",
    "InputError",
    "Inputs",
    "ModelClosedError",
    "Prediction",
    "PredictionResult",
    "Predictor",
    "TrunkState",
    "TrunkStateError",
    "WeightsNotFoundError",
    "__version__",
    "available",
    "describe",
    "get_model",
    "known_models",
    "load",
    "load_inputs",
    "load_model",
    "predict",
    "predict_batch",
    "protein",
    "registered_models",
    "resolve",
]


def __getattr__(name: str) -> Any:
    """Import optional inference dependencies only when their public API is used."""
    if name not in _LAZY:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
    value = getattr(import_module(_LAZY[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
