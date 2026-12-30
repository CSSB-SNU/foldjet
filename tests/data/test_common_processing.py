"""Shared chemistry processing must preserve both supported token layouts."""

import importlib
from pathlib import Path

import pytest

import foldjet

#: Every name a file must not be called after. A file named for a model is a
#: file someone will put model-specific code in, and the point of this port is
#: that a model is a ROW in a table, not a module.
_MODEL_NAMES = (
    "af3",
    "alphafold",
    "boltz",
    "chai1",
    "esmc",
    "esmfold",
    "intellifold",
    "openbind",
    "opendde",
    "openfold",
    "protenix",
    "rosettafold",
)


def test_no_file_is_named_after_a_model():
    """Across the whole package, with the exceptions named below.

    `architectures/` holds complete networks, and a network IS one model's
    topology -- naming those files after their model is what they are for. The
    same holds for the exemptions in `exempt` below.
    Nothing else gets to: a configuration, a constant table or a
    feature step belongs to a RESPONSIBILITY, and the model it came from is a
    fact for its docstring.

    Directory names are left alone. A vendored upstream config tree keeps the
    vendor's own layout so it can be diffed against the source it was taken
    from, and a provenance record is keyed by the model whose weights it
    documents.
    """
    root = Path(foldjet.__file__).parent
    #: Where a file is named after its model by what it is: the networks, the
    #: converters (one per release, keyed by the release whose files it reads,
    #: like the provenance records) and the design models (``design/``: every
    #: design family is organised per user-facing model, as its directories are).
    exempt = [
        root / "models" / "architectures",
        root / "models" / "checkpoints" / "converters",
        root / "models" / "design",
    ]
    offenders = [
        path
        for path in root.rglob("*.py")
        if not any(directory in path.parents for directory in exempt)
        and any(name in path.stem.lower() for name in _MODEL_NAMES)
    ]
    assert offenders == [], offenders


@pytest.mark.parametrize(
    "module",
    [
        "foldjet.data.features.protenix_constants",
        "foldjet.data.features.opendde_tokenizer",
        "foldjet.runtime.eval.protenix_clash",
        "foldjet.models.modules.ops.opendde_layer_norm",
    ],
)
def test_retired_modules_are_not_compatibility_wrappers(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)
