"""The native generation path names only checkpoint families that exist.

c385840 shipped PXDesign/BoltzGen native backends with
``checkpoint_family = "protenix"``, which is no registered model (KeyError at
load). No GPU, no weights.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

generation = pytest.importorskip("foldjet.design.generation")

GEN = Path(generation.__file__).parent


def _families() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for path in sorted(GEN.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            targets = []
            if isinstance(node, ast.Assign):
                targets = [t for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                targets = [node.target]
            for target in targets:
                value = getattr(node, "value", None)
                if target.id == "checkpoint_family" and isinstance(value, ast.Constant) and value.value:
                    found.append((path.name, value.value))
        # also any literal first argument of load_checkpoint(...)
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", getattr(node.func, "attr", "")) == "load_checkpoint"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                found.append((path.name, node.args[0].value))
    return found


def test_every_declared_checkpoint_family_is_a_registered_model():
    from foldjet import models

    registered = set(models.registered_models())
    bad = [(f, fam) for f, fam in _families() if fam not in registered]
    assert not bad, f"unknown checkpoint family (registered: {sorted(registered)}): {bad}"


def test_the_guard_rejects_an_unknown_family():
    from foldjet import models

    with pytest.raises(KeyError, match="unknown model 'protenix'"):
        models.entry("protenix")


@pytest.mark.parametrize("model", ["pxdesign", "boltzgen"])
def test_af3_family_backends_resolve_their_family_and_name_missing_weights(model, tmp_path):
    torch = pytest.importorskip("torch")
    from foldjet import models

    backend = generation.get_backend(model)
    assert backend.checkpoint_family in models.registered_models()
    missing = tmp_path / "nope.pt"
    with pytest.raises(FileNotFoundError, match=rf"weights missing: {model}.*{missing.name}"):
        backend.load(missing, torch.device("cpu"))
    assert model in generation.NATIVE_MODELS
