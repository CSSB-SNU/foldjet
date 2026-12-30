"""``foldjet.models.diffusion`` must stay movable into its own package.

No import of another foldjet module (bar the seed contract, ``SEED_CONTRACT``) or
of the engine.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

import foldjet.models.diffusion as diffusion

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(diffusion.__file__).parent


def _imports(path: Path) -> Iterator[str]:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module


#: The one dependence outside the package: every seed in FoldJet goes through the
#: seed contract (``foldjet.runtime.utils.seed``: one seeding of torch / numpy / python
#: for every model), so the samplers take it from there rather than keep a copy.
SEED_CONTRACT = "foldjet.runtime.utils.seed"


def test_imports_stay_inside_the_subpackage():
    offenders = []
    for path in sorted(ROOT.rglob("*.py")):
        for module in _imports(path):
            top = module.split(".")[0]
            if top == "foldjet":
                if not (
                    module == "foldjet.models.diffusion"
                    or module.startswith("foldjet.models.diffusion.")
                    or module == SEED_CONTRACT
                ):
                    offenders.append((str(path.relative_to(ROOT)), module))
            elif top in ("foldjet_engine", "miniworld_engine"):
                offenders.append((str(path.relative_to(ROOT)), module))
    assert not offenders, offenders


def test_public_names_import():
    for name in diffusion.__all__:
        assert getattr(diffusion, name) is not None, name
