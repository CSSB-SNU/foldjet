"""Turn what a user hands ``foldjet fold`` into one of FoldJet's input forms.

Accepted, detected from the file (or the argument itself):

* FASTA (``.fasta`` / ``.fa`` / ``.faa`` / ``.fas`` / ``.fna``, or text from ``>``).
  A header ``>ID|TYPE`` or ``>ID|TYPE|MSA`` (the Boltz FASTA convention) names the
  chain id, the molecule type (``protein``, ``dna``, ``rna``, ``ccd``, ``smiles``) and,
  for protein / RNA, an A3M alignment (a path relative to the FASTA file; ``empty``
  for none). Any other header is only a label: the type is read from the sequence
  (only A/C/G/T: DNA; only A/C/G/U: RNA; else protein) and chain ids are given in
  order (A, B, ...). A ``ccd`` record holds one or more CCD codes (``ATP``, or
  ``NAG NAG`` for a glycan); a ``smiles`` record holds one SMILES string.
* AlphaFold 3 JSON (``.json``).
* FoldJet's YAML input (``.yaml`` / ``.yml``; docs/guides/INPUTS-AND-OUTPUTS.md).
* A bare sequence on the command line, chains separated by ``:``
  (``MQIFVKTL...`` or ``SEQ1:SEQ2``).

FASTA and bare sequences become AlphaFold 3 JSON payloads (``dict``), the form
``foldjet.predict`` and ``foldjet.load_inputs`` already take.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from foldjet.errors import InputError

if TYPE_CHECKING:
    from collections.abc import Iterator

FASTA_SUFFIXES = {".fasta", ".fa", ".faa", ".fas", ".fna"}
YAML_SUFFIXES = {".yaml", ".yml"}
TYPES = ("protein", "dna", "rna", "ccd", "smiles")
_NO_MSA = {"", "empty", "none"}
# words of PDB / RCSB FASTA headers ("> 1ubq_A | polypeptide(L) | Chain:A"); DNA first
_PDB_TYPES = (
    ("polydeoxyribonucleotide", "dna"),
    ("polyribonucleotide", "rna"),
    ("polypeptide", "protein"),
    ("non-polymer", "ccd"),
)
_SEQUENCE_ARGUMENT = re.compile(r"[A-Za-z]+(:[A-Za-z]+)*")


@dataclass(frozen=True)
class Query:
    """A resolved user input: what to pass to ``predict`` and how to name it."""

    source: dict[str, Any] | Path
    name: str
    kind: str  # "fasta" | "sequence" | "json" | "yaml"

    @property
    def is_yaml(self) -> bool:
        """YAML inputs carry their own sample count; the others take the default."""
        return self.kind == "yaml"


def target_name(text: str) -> str:
    """Make a file-name-safe target name (AF3 JSON ``name``) from a label."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._") or "prediction"
    return name[:64]


def _chain_ids() -> Iterator[str]:
    """Yield AF3 chain ids in order: A, B, ..., Z, AA, AB, ..."""
    letters = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    yield from letters
    for first in letters:
        for second in letters:
            yield first + second


def _infer_type(sequence: str) -> str:
    letters = set(sequence.upper())
    if letters <= set("ACGT"):
        return "dna"
    if letters <= set("ACGU"):
        return "rna"
    return "protein"


def _records(text: str) -> list[tuple[str, str]]:
    records: list[tuple[str, list[str]]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith(">"):
            records.append((line[1:].strip(), []))
        elif not records:
            message = "FASTA input must start with a '>' header line"
            raise InputError(message)
        else:
            records[-1][1].append(line)
    if not records:
        message = "The FASTA input has no records"
        raise InputError(message)
    return [(header, "".join(lines)) for header, lines in records]


def _pdb_type(header: str) -> str | None:
    """Return the type a PDB/RCSB-style header names (``| polypeptide(L) |``)."""
    lower = header.lower()
    for word, kind in _PDB_TYPES:
        if word in lower:
            return kind
    return None


def _header(header: str) -> tuple[str | None, str | None, str | None]:
    """Split ``ID|TYPE[|MSA]`` into (chain id, type, msa); else only a type, if any."""
    parts = [p.strip() for p in header.split("|")]
    if len(parts) >= 2 and parts[1].lower() in TYPES:  # noqa: PLR2004 - ID|TYPE
        chain = parts[0].upper() or None
        msa = parts[2] if len(parts) > 2 else None  # noqa: PLR2004 - ID|TYPE|MSA
        return chain, parts[1].lower(), msa
    return None, _pdb_type(header), None


def _ligand_in_parentheses(sequence: str) -> str | None:
    """Return ``CA`` for ``(CA)``: FoldJet's YAML-era way of writing a CCD ligand."""
    match = re.fullmatch(r"\(([A-Za-z0-9 ,]+)\)", sequence.strip())
    return match.group(1) if match else None


def _msa_text(path: str | None, base_dir: Path, kind: str, chain: str) -> str | None:
    if path is None or path.lower() in _NO_MSA:
        return None
    if kind not in {"protein", "rna"}:
        message = f"Chain {chain}: an MSA is only read for protein and RNA chains"
        raise InputError(message)
    file = (base_dir / path).expanduser()
    if not file.is_file():
        message = f"Chain {chain}: MSA file not found: {file}"
        raise InputError(message)
    return file.read_text()


def _entry(kind: str, chain: str, sequence: str, msa: str | None) -> dict[str, Any]:
    if kind == "ccd":
        codes = [c for c in re.split(r"[\s,]+", sequence.strip().upper()) if c]
        return {"ligand": {"id": chain, "ccdCodes": codes}}
    if kind == "smiles":
        return {"ligand": {"id": chain, "smiles": sequence.strip()}}
    body: dict[str, Any] = {"id": chain, "sequence": sequence.upper()}
    if kind == "protein":
        body.update(unpairedMsa=msa or "", pairedMsa="", templates=[])
    elif kind == "rna" and msa is not None:
        body["unpairedMsa"] = msa
    return {kind: body}


def from_fasta(text: str, *, name: str, base_dir: str | Path = ".") -> dict[str, Any]:
    """Build an AlphaFold 3 JSON payload from FASTA text (headers: module doc)."""
    base = Path(base_dir)
    parsed = []
    for header, record in _records(text):
        chain, kind, msa = _header(header)
        if not record:
            message = f"FASTA record {header!r} has no sequence"
            raise InputError(message)
        sequence = record
        ligand = _ligand_in_parentheses(sequence)
        if ligand is not None and kind in {None, "ccd"}:
            kind, sequence = "ccd", ligand
        kind = kind or _infer_type(sequence)
        if kind in {"protein", "dna", "rna"} and not sequence.isalpha():
            message = (
                f"FASTA record {header!r}: a {kind} sequence may hold letters only; "
                "mark a ligand with '>ID|ccd' or '>ID|smiles'"
            )
            raise InputError(message)
        if chain is not None and not (chain.isalpha() and chain.isascii()):
            message = f"FASTA record {header!r}: chain ids are letters (A, B, ... AA)"
            raise InputError(message)
        parsed.append((chain, kind, sequence, msa, header))
    taken = [c for c, *_ in parsed if c is not None]
    if len(taken) != len(set(taken)):
        message = "Chain ids in the FASTA headers must be unique"
        raise InputError(message)
    free = (c for c in _chain_ids() if c not in taken)
    sequences = []
    for chain, kind, sequence, msa, _ in parsed:
        chain_id = chain or next(free)
        sequences.append(
            _entry(kind, chain_id, sequence, _msa_text(msa, base, kind, chain_id))
        )
    return {"name": target_name(name), "sequences": sequences}


def from_sequence(argument: str, *, name: str = "query") -> dict[str, Any]:
    """Build a payload from ``SEQ`` or ``SEQ1:SEQ2`` typed on the command line."""
    records = "\n".join(f">{i}\n{s}" for i, s in enumerate(argument.split(":")))
    return from_fasta(records, name=name)


def _sniff(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in FASTA_SUFFIXES:
        return "fasta"
    if suffix == ".json":
        return "json"
    if suffix in YAML_SUFFIXES:
        return "yaml"
    head = path.read_text(errors="replace").lstrip()[:1]
    return {">": "fasta", "{": "json"}.get(head, "yaml")


def _exists(path: Path) -> bool:
    """Tell whether ``path`` exists; a long sequence is no file name (ENAMETOOLONG)."""
    try:
        return path.exists()
    except OSError:
        return False


def read_query(argument: str | Path) -> Query:
    """Resolve a path (FASTA / AF3 JSON / YAML) or a bare sequence."""
    path = Path(argument).expanduser()
    if not _exists(path):
        text = str(argument).strip()
        if _SEQUENCE_ARGUMENT.fullmatch(text) and len(text) > 1:
            return Query(from_sequence(text), "query", "sequence")
        message = (
            f"Input not found: {argument} (give a FASTA, JSON or YAML file, "
            "or a sequence)"
        )
        raise InputError(message)
    if path.is_dir():
        message = (
            f"{path} is a directory; fold one input at a time, "
            "or use `foldjet fold-batch`"
        )
        raise InputError(message)
    kind = _sniff(path)
    if kind == "fasta":
        payload = from_fasta(path.read_text(), name=path.stem, base_dir=path.parent)
        return Query(payload, payload["name"], "fasta")
    if kind == "json":
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            message = f"{path}: not valid JSON ({error})"
            raise InputError(message) from error
        name = data.get("name") if isinstance(data, dict) else None
        return Query(path.resolve(), target_name(name or path.stem), "json")
    from foldjet.data.inputs.build import load  # noqa: PLC0415 - YAML only

    target = load(path)
    return Query(path.resolve(), target_name(target.spec.name or path.stem), "yaml")
