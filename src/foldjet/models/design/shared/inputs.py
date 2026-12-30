"""Which backbones a ``design sample`` / ``design score`` run covers, and what each is called.

A run names its backbones as paths, directories (every ``.pdb`` / ``.cif`` / ``.mmcif`` in
them, not recursive), glob patterns or list files (one path per line, ``#`` comments).
The *name* of a backbone is its file's stem; it names the outputs and, through
:func:`backbone_seed`, the backbone's own seed, so a backbone's results do not depend on
which other backbones were in the run or on their order.
"""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from foldjet.runtime.utils import seed as seeding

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


def expand(specs: Iterable[str | Path], lists: Iterable[str | Path] = ()) -> list[Path]:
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
                p
                for p in path.iterdir()
                if p.suffix.lower() in SUFFIXES and p.is_file()
            )
            if not files:
                message = f"{path}: no {'/'.join(SUFFIXES)} file in this directory"
                raise ValueError(message)
            found += files
        elif path.is_file():
            found.append(path)
        elif _GLOB_CHARACTERS & set(text):
            files = sorted(Path(p) for p in glob.glob(str(path), recursive=True))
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


# ---------------------------------------------------------------------------------------------
# The manifest: per-backbone options.
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Options:
    """What one backbone asks for beyond the run's own settings (``None`` / empty: the run's value).

    ``chains`` are the chains to design (score: to count); ``fixed`` keeps residues
    (``CHAIN:1,5-9`` entries); ``redesigned`` designs only those residues and keeps every
    other (the LigandMPNN ``redesigned_residues`` meaning); ``omit`` and ``bias`` are the
    amino acids no sample may use and the logit bias; ``num`` the sequences, ``orders`` the
    decoding orders of a score; ``seed`` replaces the backbone's derived seed; ``ligand``
    ``False`` drops the ligand atoms (LigandMPNN without its atom context).
    """

    chains: tuple[str, ...] | None = None
    fixed: tuple[str, ...] = ()
    redesigned: tuple[str, ...] = ()
    omit: str | None = None
    bias: dict[str, float] | None = None
    num: int | None = None
    temperature: float | None = None
    orders: int | None = None
    seed: int | None = None
    ligand: bool | None = None


@dataclass(frozen=True)
class Backbone:
    """One structure of a run: its file, its name (outputs, seed) and its options."""

    path: Path
    name: str
    options: Options = Options()


#: manifest key -> Options field (the official spellings are accepted beside ours).
_KEYS = {
    "chains": "chains", "designed_chains": "chains", "chains_to_design": "chains",
    "chain_id": "chains",
    "fixed": "fixed", "fixed_positions": "fixed", "fixed_residues": "fixed",
    "redesigned": "redesigned", "redesigned_residues": "redesigned",
    "omit": "omit", "omit_AA": "omit", "omit_aa": "omit",
    "bias": "bias", "bias_AA": "bias", "bias_aa": "bias",
    "num": "num", "num_seq_per_target": "num", "sequences": "num",
    "temperature": "temperature", "sampling_temp": "temperature",
    "orders": "orders", "seed": "seed",
    "ligand": "ligand", "ligand_context": "ligand", "ligand_mpnn_use_atom_context": "ligand",
}  # fmt: skip
_IDENTITY = {"name", "path", "pdb", "pdb_path"}


def _chains(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(c for c in value.replace(",", " ").split() if c)
    if isinstance(value, list | tuple):
        if len(value) == 2 and all(isinstance(v, list | tuple) for v in value):
            value = value[0]  # the official chain_id jsonl: [[designed], [fixed]]
        return tuple(str(c) for c in value)
    message = f"chains: a list or 'A,B', not {value!r}"
    raise ValueError(message)


def _residues(value: object) -> tuple[str, ...]:
    """Fixed / redesigned residues as ``CHAIN:1,5-9`` entries, from any of the three spellings.

    ``{"A": [1, 2], "B": []}`` (ProteinMPNN's fixed-positions jsonl), ``"A12 A13 B3"`` (LigandMPNN's
    residue strings) or ``"A:1,5-9"`` / ``["A:1,5-9"]`` (ours).
    """
    if value in (None, "", [], {}):
        return ()
    if isinstance(value, dict):
        return tuple(
            f"{chain}:{','.join(str(int(n)) for n in numbers)}"
            for chain, numbers in value.items()
            if numbers
        )
    tokens = value.replace(";", " ").split() if isinstance(value, str) else list(value)
    entries = []
    for token in map(str, tokens):
        if ":" in token:
            entries.append(token)
        elif token[:1].isalpha() and token[1:].lstrip("-").isdigit():
            entries.append(
                f"{token[0]}:{token[1:]}"
            )  # LigandMPNN: chain letter + number
        else:
            message = f"{token!r}: a residue reads A12 or A:12 or A:1,5-9"
            raise ValueError(message)
    return tuple(entries)


def _options(record: dict[str, object], where: str) -> Options:
    fields: dict[str, object] = {}
    for key, value in record.items():
        if key in _IDENTITY:
            continue
        if key.startswith(("seq_chain_", "coords_chain_")):
            message = (
                f"{where}: a parsed-structure record (ProteinMPNN's parse_multiple_chains output) "
                "carries no file; give the structure's path"
            )
            raise ValueError(message)
        if key in ("tied", "tied_positions"):
            message = f"{where}: tied positions are not supported"
            raise ValueError(message)
        field = _KEYS.get(key)
        if field is None:
            message = f"{where}: unknown option {key!r}"
            raise ValueError(message)
        fields[field] = value
    out: dict[str, object] = {}
    for field, value in fields.items():
        if field == "chains":
            out[field] = _chains(value)
        elif field in ("fixed", "redesigned"):
            out[field] = _residues(value)
        elif field == "omit":
            out[field] = (
                "".join(value) if isinstance(value, list | tuple) else str(value)
            )
        elif field == "bias":
            out[field] = {str(k): float(v) for k, v in dict(value).items()}  # type: ignore[arg-type]
        elif field in ("num", "orders", "seed"):
            out[field] = int(value)  # type: ignore[call-overload]
        elif field == "temperature":
            first = str(value).split()[0] if isinstance(value, str) else value
            out[field] = float(first)  # type: ignore[arg-type]
        elif field == "ligand":
            out[field] = (
                bool(int(value)) if isinstance(value, str | int) else bool(value)
            )
    return Options(**out)  # type: ignore[arg-type]


def read_manifest(path: str | Path) -> list[Backbone]:
    """The backbones of a manifest, in order.

    Three layouts, told apart by content: JSON Lines (one object per line), a JSON list of
    objects, or a JSON object ``{"path": options}`` as LigandMPNN's ``--pdb_path_multi``
    (the value is ``""``, an options object, or a residue string meaning ``fixed``).
    An object has ``path`` (or ``pdb`` / ``pdb_path``; relative paths are relative to the
    manifest), optionally ``name`` (default: the file stem) and any of: ``chains``, ``fixed``,
    ``redesigned``, ``omit``, ``bias``, ``num``, ``temperature``, ``orders``, ``seed``,
    ``ligand``, in ours or the official spellings (``fixed_positions``, ``omit_AA``,
    ``bias_AA``, ``num_seq_per_target``, ``sampling_temp``, ``redesigned_residues``, ...).
    """
    path = Path(path)
    text = path.read_text()
    records: list[tuple[str, dict[str, object]]]
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        loaded = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(loaded, dict) and _IDENTITY & loaded.keys():
        loaded = [loaded]  # a JSON Lines file of one record
    if isinstance(loaded, dict):
        records = []
        for key, value in loaded.items():
            if isinstance(value, dict):
                record = {"path": key, **value}
            elif value in ("", None):
                record = {"path": key}
            else:
                record = {"path": key, "fixed": value}
            records.append((key, record))
    elif isinstance(loaded, list):
        records = [(f"{path.name}[{i}]", dict(r)) for i, r in enumerate(loaded)]
    else:
        message = f"{path}: a manifest is JSON Lines, a JSON list or a JSON object"
        raise ValueError(message)

    backbones: list[Backbone] = []
    seen: dict[str, Path] = {}
    for where, record in records:
        given = record.get("path", record.get("pdb", record.get("pdb_path")))
        if given is None:
            message = f"{where}: no path"
            raise ValueError(message)
        file = Path(str(given))
        if not file.is_absolute() and not file.exists():
            file = path.parent / file
        if not file.is_file():
            message = f"{where}: {given}: no such file"
            raise ValueError(message)
        if file.suffix.lower() not in SUFFIXES:
            message = f"{file.name}: expected a .pdb, .cif or .mmcif file"
            raise ValueError(message)
        name = str(record.get("name") or file.stem)
        if name in seen:
            message = f"{seen[name]} and {file} are both called {name!r}: their outputs would collide"
            raise ValueError(message)
        seen[name] = file
        backbones.append(Backbone(file, name, _options(record, where)))
    return backbones


def plain(paths: Sequence[Path]) -> list[Backbone]:
    """Backbones with the run's own options, named by file stem."""
    return [Backbone(p, p.stem) for p in paths]


def check_names(backbones: list[Backbone]) -> list[Backbone]:
    """``backbones`` unchanged, or ``ValueError`` when two share a name (their outputs would collide)."""
    seen: dict[str, Path] = {}
    for backbone in backbones:
        if backbone.name in seen:
            message = (
                f"{seen[backbone.name]} and {backbone.path} are both called "
                f"{backbone.name!r}: their outputs would collide"
            )
            raise ValueError(message)
        seen[backbone.name] = backbone.path
    return backbones
