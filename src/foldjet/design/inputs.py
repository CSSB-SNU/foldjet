"""Which backbones a ``design sample`` / ``design score`` run covers, and what each is called.

A run names its backbones as paths, directories (every ``.pdb`` / ``.cif`` / ``.mmcif`` in
them, not recursive), glob patterns or list files (one path per line, ``#`` comments).
The *name* of a backbone is its file's stem; it names the outputs and, through
:func:`backbone_seed`, the backbone's own seed, so a backbone's results do not depend on
which other backbones were in the run or on their order.
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import TYPE_CHECKING

from foldjet.utils import seed as seeding

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

#: File types the structure reader accepts.
SUFFIXES = (".pdb", ".cif", ".mmcif")
_GLOB_CHARACTERS = frozenset("*?[")


def backbone_seed(seed: int, name: str) -> int:
    """The seed of backbone ``name`` in a run seeded ``seed`` (``derive(seed, "backbone", name)``).

    ``design sample STRUCTURE --seed backbone_seed(S, name)`` reproduces what the batched
    run did for that backbone, whatever it was batched with.
    """
    return seeding.derive(seed, "backbone", name)


def _list_file(path: Path) -> list[str]:
    entries = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        entries.append(line)
    return entries


def expand(
    specs: Iterable[str | Path], lists: Iterable[str | Path] = ()
) -> list[Path]:
    """The structure files named by ``specs`` and the list files ``lists``, in order, no repeats.

    Raises ``ValueError`` for something that names no file, an empty directory or glob, a
    file of an unsupported type, or two files with the same stem (they would write the
    same outputs).
    """
    texts: list[tuple[str, Path | None]] = [(str(s), None) for s in specs]
    for listing in lists:
        listing = Path(listing)
        if not listing.is_file():
            message = f"{listing}: no such list file"
            raise ValueError(message)
        texts += [(entry, listing.parent) for entry in _list_file(listing)]

    found: list[Path] = []
    for text, relative_to in texts:
        path = Path(text)
        if relative_to is not None and not path.is_absolute() and not path.exists():
            path = relative_to / path
        if path.is_dir():
            files = sorted(
                p for p in path.iterdir() if p.suffix.lower() in SUFFIXES and p.is_file()
            )
            if not files:
                message = f"{path}: no {'/'.join(SUFFIXES)} file in this directory"
                raise ValueError(message)
            found += files
        elif path.is_file():
            found.append(path)
        elif _GLOB_CHARACTERS & set(text):
            files = sorted(Path(p) for p in glob.glob(str(path), recursive=True))  # noqa: PTH207
            files = [p for p in files if p.is_file()]
            if not files:
                message = f"{text}: the pattern matches no file"
                raise ValueError(message)
            found += files
        else:
            message = f"{text}: no such file or directory"
            raise ValueError(message)

    ordered, done = [], set()
    for path in found:
        key = path.resolve()
        if key not in done:
            done.add(key)
            ordered.append(path)
    names: dict[str, Path] = {}
    for path in ordered:
        if path.suffix.lower() not in SUFFIXES:
            message = f"{path.name}: expected a .pdb, .cif or .mmcif file"
            raise ValueError(message)
        if path.stem in names:
            message = (
                f"{names[path.stem]} and {path} are both called {path.stem!r}: "
                "their outputs would collide"
            )
            raise ValueError(message)
        names[path.stem] = path
    return ordered


def names(paths: Sequence[Path]) -> list[str]:
    """The backbones' names, in order."""
    return [p.stem for p in paths]
