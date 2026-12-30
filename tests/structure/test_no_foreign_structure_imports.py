"""The runtime does not import gemmi, biotite, atomworks, BioMol, DataCooker, Biopython or ProDy.

FoldJet reads, writes and edits structures on its own native core (``foldjet.data.structure``). A module may import one of these packages
only if it is listed in :data:`ALLOWED` with the reason; a new import anywhere else fails this test. The list is the debt: each line is
a place that still needs the core to grow (or a build tool that runs once, never during a fold or a design run).
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "foldjet"
FOREIGN = {
    "gemmi",
    "biotite",
    "atomworks",
    "biomol",
    "datacooker",
    "DataCooker",
    "BioMol",
    "Bio",
    "prody",
    "ProDy",
}

BUILD = (
    "build tool: runs once to make a database / data set, not on a fold or design path"
)
DEBUG = "FOLDJET_NATIVE_IO=0: upstream's own package, a debugging switch (no silent fall-back)"
NAMED = "the stand-in modules that answer to the package's name, or a patch applied only when the real package is active"
BIOMOL = "BioMol containers of the CCD / template featurisation: still the prediction data layer (no native replacement yet)"
REFERENCE = "reference scorer: Biopython's own mmCIF parser is the independent check (tests and tools only, never a fold or design path)"

#: path under src/foldjet -> why it may import one of the packages
ALLOWED: dict[str, str] = {
    "data/ccd/build.py": BUILD,
    "data/ccd/mol.py": BIOMOL,
    "data/inputs/template_mol.py": BIOMOL,
    "runtime/eval/structure.py": REFERENCE,
}


def _imports(path: Path) -> set[str]:
    """Which of the foreign packages ``path`` imports; empty if it is not there.

    A listed path that no longer exists is a stale entry, which is what
    ``test_every_allowed_entry_still_imports_something`` reports -- so a
    missing file answers "imports nothing" rather than raising inside the
    comprehension that asks.
    """
    if not path.is_file():
        return set()
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module.split(".")[0])
    return found & FOREIGN


def test_only_listed_modules_import_a_foreign_structure_package() -> None:
    hits = {
        str(p.relative_to(SRC)): sorted(_imports(p))
        for p in sorted(SRC.rglob("*.py"))
        if _imports(p)
    }
    unlisted = {k: v for k, v in hits.items() if k not in ALLOWED}
    assert not unlisted, (
        f"imports of gemmi / biotite / atomworks / biomol outside the allowed list: {unlisted}"
    )


def test_every_allowed_entry_still_imports_something() -> None:
    stale = [k for k in ALLOWED if not _imports(SRC / k)]
    assert not stale, (
        f"no longer importing a foreign package, drop from ALLOWED: {stale}"
    )
