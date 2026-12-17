"""FoldJet's own release converters: a vendor checkpoint -> ``<model>.bin.zst``.

One module per release family; :data:`REGISTRY` names the module of each
model. A module exposes ``MODELS`` (the names it converts) and
``convert(model, checkpoint, output) -> Path``, which writes
``output/<model>.bin.zst`` and returns its path. Shared pieces:

* :mod:`.records`: the blob writer (FoldJet's record codec) and reader;
* :mod:`.tensors`: layout transforms and block stacking;
* :mod:`.blocks`: the AF3-lineage modules, parameterised by leaf names;
* :mod:`.alphabets`: residue-alphabet permutations against FoldJet's;
* :mod:`.release`: release-versus-spec checks.

Adding a model: write ``<family>.py`` with ``MODELS`` and ``convert`` and add
one line here. Provenance of the key maps: ``licenses/THIRD_PARTY_NOTICES.md``.
Importing this package loads no NumPy and no Torch.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

#: Model name (as ``convert --model`` and ``sources.json`` ``converter`` spell
#: it) -> the module of this package that converts its release.
REGISTRY: dict[str, str] = {
    "intellifold2": "intellifold2",
    "chai1": "chai1",
    "protenix1": "protenix",
    "protenix2": "protenix",
    "opendde": "opendde",
    "opendde_v2": "opendde",
    "mol1": "mol1",
    "openfold3": "openfold3",
    "openbind0": "openfold3",
    "rosettafold3": "rosettafold3",
    "boltz2": "boltz2",
    "esmfold2": "esmfold2",
    "esmfold2_fast": "esmfold2",
}


def converter(model: str) -> Callable[[str, Path, Path], Path]:
    """Return the ``convert`` function of ``model``'s module."""
    if model not in REGISTRY:
        message = f"No in-repo converter for {model!r}"
        raise KeyError(message)
    module = importlib.import_module(f"{__name__}.{REGISTRY[model]}")
    if model not in module.MODELS:
        message = f"{module.__name__} does not convert {model!r}"
        raise KeyError(message)
    return module.convert


def convert(model: str, checkpoint: Path, output: Path) -> Path:
    """Convert ``model``'s release ``checkpoint`` into ``output/<model>.bin.zst``."""
    return converter(model)(model, checkpoint, output)
