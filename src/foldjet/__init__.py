"""FoldJet — AlphaFold 3-family structure prediction and protein design on one GPU engine.

Public entry points (:func:`predict`, :func:`predict_batch`, :func:`load_model`,
:func:`load_inputs`, :func:`protein`) are loaded lazily so ``import foldjet`` stays
fast and does not initialize CUDA until a model is loaded.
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

# first: the allocator default (expandable segments) before anything touches CUDA
from foldjet.runtime import allocator  # noqa: F401, I001

from foldjet.errors import (
    ConcurrentCallError,
    FoldJetError,
    InputError,
    ModelClosedError,
    TrunkStateError,
)
from foldjet.models import describe, get_model, known_models, load, registered_models
from foldjet.models.checkpoints import available, resolve
from foldjet.models.config import Config

if TYPE_CHECKING:
    from foldjet.api import Predictor, load_model, predict
    from foldjet.models import design
    from foldjet.runtime.batch import BatchResult, predict_batch
    from foldjet.runtime.inputs import Inputs, load_inputs, protein
    from foldjet.runtime.prediction import Prediction
    from foldjet.runtime.result import PredictionResult
    from foldjet.runtime.stages import TrunkState

_LAZY = {
    "Inputs": "foldjet.runtime.inputs",
    "load_inputs": "foldjet.runtime.inputs",
    "protein": "foldjet.runtime.inputs",
    "Predictor": "foldjet.api",
    "load_model": "foldjet.api",
    "predict": "foldjet.api",
    "predict_batch": "foldjet.runtime.batch",
    "BatchResult": "foldjet.runtime.batch",
    "Prediction": "foldjet.runtime.prediction",
    "PredictionResult": "foldjet.runtime.result",
    "TrunkState": "foldjet.runtime.stages",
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
    "__version__",
    "available",
    "describe",
    "design",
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
    if name == "design":
        value = import_module("foldjet.models.design")
        globals()[name] = value
        return value
    if name not in _LAZY:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
    value = getattr(import_module(_LAZY[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
