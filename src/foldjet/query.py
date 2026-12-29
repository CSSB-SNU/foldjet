"""Turn what a user hands ``foldjet fold`` into one of FoldJet's input forms.

Accepted, detected from the file (or the argument itself):

* FASTA (``.fasta`` / ``.fa`` / ``.faa`` / ``.fas`` / ``.fna``, or text from ``>``).
  A header ``>ID|TYPE`` or ``>ID|TYPE|MSA`` (the Boltz FASTA convention) names the
  chain id, the molecule type (``protein``, ``dna``, ``rna``, ``ccd``, ``smiles``) and,
  for protein / RNA, an A3M alignment (a path relative to the FASTA file; ``empty``
  for none). Any other header is only a label: the type is read from the sequence
  (only A/C/G/T: DNA; only A/C/G/U: RNA; else protein) and chain ids are given in
  order (A, B, ...). An RCSB header ``>1HSG_1|Chains A, B|HIV-1 PROTEASE|...``
  (also ``Chain A`` and ``Chains A[auth H], B[auth L]``) gives one copy per listed
  chain, named by its author id where given. In a protein, DNA or RNA sequence a
  modified residue is written inline as its CCD code (``QKE(SEP)TLH``); it
  becomes the AF3 ``modifications`` entry. A ``ccd`` record holds one or more CCD
  codes (``ATP``, or ``NAG NAG`` for a glycan); a ``smiles`` record holds one
  SMILES string.
* AlphaFold 3 JSON (``.json``).
* FoldJet's YAML input (``.yaml`` / ``.yml``; docs/guides/INPUTS-AND-OUTPUTS.md).
* A bare sequence on the command line, chains separated by ``:``
  (``MQIFVKTL...`` or ``SEQ1:SEQ2``).

FASTA and bare sequences become AlphaFold 3 JSON payloads (``dict``), the form
``foldjet.predict`` and ``foldjet.load_inputs`` already take.
"""

from __future__ import annotations

import difflib
import itertools
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from foldjet.errors import InputError, InputWarning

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
    #: the directory an AF3 JSON's own relative MSA / template paths are read from,
    #: kept when ``--name`` turns the file into the payload it holds
    base_dir: Path | None = None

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


_RCSB_CHAINS = re.compile(r"^chains?\s+(?P<list>.+)$", re.IGNORECASE)
_RCSB_CHAIN = re.compile(
    r"^(?P<label>[A-Za-z0-9]+)(?:\s*\[\s*auth\s+(?P<auth>[A-Za-z0-9]+)\s*\])?$"
)
# first words of database headers (">sp|P0CG48|UBC_HUMAN"): never a chain id + type
_DATABASE_TAGS = {"sp", "tr", "gi", "ref", "pdb", "gb", "emb", "dbj", "lcl", "sw"}


def _rcsb_chains(header: str) -> list[str] | None:
    """Chain names of an RCSB header (``1HSG_1|Chains A, B|...``), else None.

    ``Chains A[auth H], B[auth L]`` names the chains by their author ids (H, L),
    the ones the PDB file shows. Returns the names in order, or ``[]`` when the
    list cannot be read at all; names that are no FoldJet chain ids (lowercase
    duplicates, digits) become "" so the caller numbers all the copies itself.
    """
    parts = [p.strip() for p in header.split("|")]
    if len(parts) < 2:  # noqa: PLR2004 - ID|Chains LIST
        return None
    match = _RCSB_CHAINS.match(parts[1])
    if match is None:
        return None
    names = []
    for item in match["list"].split(","):
        chain = _RCSB_CHAIN.match(item.strip())
        if chain is None:
            return []
        names.append((chain["auth"] or chain["label"]).upper())
    ok = all(n.isalpha() and n.isascii() for n in names) and len(set(names)) == len(
        names
    )
    return names if ok else [""] * len(names)


def _header(header: str) -> tuple[list[str] | None, str | None, str | None]:
    """Split a header into (chain ids, type, msa).

    ``ID|TYPE[|MSA]`` names one chain. An RCSB header (``ID|Chains A, B|...``) lists
    the chains of one entity: one copy per chain. Any other header is only a label
    (the type may follow from a PDB-style type word).
    """
    parts = [p.strip() for p in header.split("|")]
    if len(parts) >= 2 and parts[1].lower() in TYPES:  # noqa: PLR2004 - ID|TYPE
        chain = parts[0].upper() or None
        msa = parts[2] if len(parts) > 2 else None  # noqa: PLR2004 - ID|TYPE|MSA
        return ([chain] if chain else None), parts[1].lower(), msa
    rcsb = _rcsb_chains(header)
    if rcsb is not None:
        if not rcsb:
            warnings.warn(
                f"FASTA header {header!r}: cannot read the chain list, so ONE copy "
                "is folded. Write one record per chain, or '>A|protein' headers.",
                InputWarning,
                stacklevel=2,
            )
            rcsb = [""]
        return rcsb, _pdb_type(header), None
    _reject_mistyped(parts)
    return None, _pdb_type(header), None


def _reject_mistyped(parts: list[str]) -> None:
    """``>A|prot`` is a typo for ``>A|protein``: say so instead of folding a label."""
    if (
        len(parts) >= 2  # noqa: PLR2004 - ID|TYPE
        and parts[0].isalpha()
        and parts[0].isascii()
        and len(parts[0]) <= 2  # noqa: PLR2004 - chain-id-like
        and parts[0].lower() not in _DATABASE_TAGS
        and re.fullmatch(r"[A-Za-z]{2,12}", parts[1])
        and _pdb_type(parts[1]) is None
    ):
        guess = difflib.get_close_matches(parts[1].lower(), TYPES, n=1, cutoff=0.5)
        hint = f" (did you mean {guess[0]!r}?)" if guess else ""
        message = (
            f"FASTA header {'|'.join(parts)!r}: unknown molecule type "
            f"{parts[1]!r}{hint}. Valid types: {', '.join(TYPES)} "
            "(>A|protein, >B|ccd, >C|smiles ...)"
        )
        raise InputError(message)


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


_INLINE_CCD = re.compile(r"\(([A-Za-z0-9]{1,5})\)")
_MODIFIED_HELP = (
    "write a modified residue inline as its CCD code, e.g. QKE(SEP)TLH; "
    "ligands: '>ID|ccd' or '>ID|smiles'"
)
_CANONICAL_NA = {"dna": {"DA": "A", "DT": "T", "DG": "G", "DC": "C"}}
_CANONICAL_NA["rna"] = {"A": "A", "U": "U", "G": "G", "C": "C"}


def _modified_residues(
    sequence: str, kind: str, header: str
) -> tuple[str, list[dict[str, Any]]]:
    """Split ``QKE(SEP)TLH`` into a plain sequence and AF3 ``modifications``.

    The residue letter at a modified position is its parent amino acid when known
    (SEP -> S), else ``X`` (protein) / ``N`` (DNA, RNA); the CCD code decides the
    chemistry. Protein entries are ``ptmType`` / ``ptmPosition``; DNA / RNA entries
    ``modificationType`` / ``basePosition``.
    """
    if "(" not in sequence and ")" not in sequence:
        return sequence, []
    from foldjet.data.inputs.fasta import _MODRES_PROTEIN_PARENT  # noqa: PLC0415

    plain: list[str] = []
    mods: list[dict[str, Any]] = []
    position = 0
    while position < len(sequence):
        char = sequence[position]
        if char == "(":
            match = _INLINE_CCD.match(sequence, position)
            if match is None:
                message = (
                    f"FASTA record {header!r}: unreadable '(' in a {kind} sequence "
                    f"(a modified residue is '(CCD)', 1-5 letters or digits); "
                    + _MODIFIED_HELP
                )
                raise InputError(message)
            code = match.group(1).upper()
            canonical = _CANONICAL_NA.get(kind, {}).get(code)
            if canonical is not None:  # (DC) is just C
                plain.append(canonical)
            else:
                letter = (
                    _MODRES_PROTEIN_PARENT.get(code, "X") if kind == "protein" else "N"
                )
                plain.append(letter)
                if kind == "protein":
                    mods.append({"ptmType": code, "ptmPosition": len(plain)})
                else:
                    mods.append({"modificationType": code, "basePosition": len(plain)})
            position = match.end()
        else:
            plain.append(char)
            position += 1
    return "".join(plain), mods


def _entry(
    kind: str,
    chain: str | list[str],
    sequence: str,
    msa: str | None,
    modifications: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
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
    if modifications:
        body["modifications"] = modifications
    return {kind: body}


def _check_record(
    header: str, kind: str, sequence: str, record: str, chains: list[str] | None
) -> None:
    """Refuse a record whose sequence or chain ids cannot be folded; warn on `X`."""
    if kind in {"protein", "dna", "rna"} and not sequence.isalpha():
        message = (
            f"FASTA record {header!r}: a {kind} sequence may hold letters only; "
            + _MODIFIED_HELP
        )
        raise InputError(message)
    if kind == "protein" and "X" in _INLINE_CCD.sub("", record).upper():
        warnings.warn(
            f"FASTA record {header!r}: the protein sequence contains X "
            "(an unknown residue, folded as such); for a modified residue "
            "write its CCD code inline, e.g. (SEP)",
            InputWarning,
            stacklevel=3,
        )
    for chain in chains or []:
        if chain and not (chain.isalpha() and chain.isascii()):
            message = f"FASTA record {header!r}: chain ids are letters (A, B, ... AA)"
            raise InputError(message)


def from_fasta(text: str, *, name: str, base_dir: str | Path = ".") -> dict[str, Any]:
    """Build an AlphaFold 3 JSON payload from FASTA text (headers: module doc)."""
    base = Path(base_dir)
    parsed = []
    for header, record in _records(text):
        chains, kind, msa = _header(header)
        if not record:
            message = f"FASTA record {header!r} has no sequence"
            raise InputError(message)
        sequence = record
        ligand = _ligand_in_parentheses(sequence)
        if ligand is not None and kind in {None, "ccd"}:
            kind, sequence = "ccd", ligand
        modifications: list[dict[str, Any]] = []
        if kind not in {"ccd", "smiles"} and ligand is None:
            kind = kind or _infer_type(_INLINE_CCD.sub("", sequence))
            sequence, modifications = _modified_residues(sequence, kind, header)
        kind = kind or _infer_type(sequence)
        _check_record(header, kind, sequence, record, chains)
        parsed.append((chains, kind, sequence, msa, modifications))
    taken = [c for chains, *_ in parsed for c in chains or [] if c]
    if len(taken) != len(set(taken)):
        message = "Chain ids in the FASTA headers must be unique"
        raise InputError(message)
    free = (c for c in _chain_ids() if c not in taken)
    sequences = []
    for chains, kind, sequence, msa, modifications in parsed:
        ids = [c or next(free) for c in (chains or [""])]
        chain_id: str | list[str] = ids[0] if len(ids) == 1 else ids
        sequences.append(
            _entry(
                kind,
                chain_id,
                sequence,
                _msa_text(msa, base, kind, ids[0]),
                modifications,
            )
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


def _announce_nucleic(text: str) -> None:
    """Say once that a bare sequence of nucleotide letters is typed as DNA / RNA."""
    names = {"dna": "ACGT", "rna": "ACGU"}
    for kind, letters in names.items():
        chains = [
            _chain_name(i)
            for i, chain in enumerate(text.split(":"))
            if _infer_type(chain) == kind
        ]
        if chains:
            subject = (
                "this"
                if len(chains) == 1 and ":" not in text
                else "chain " + ", ".join(chains)
            )
            warnings.warn(
                f"Treating {subject} as {kind.upper()} (letters {letters} only); "
                "write >A|protein in a FASTA to override",
                InputWarning,
                stacklevel=3,
            )


def _chain_name(index: int) -> str:
    return list(itertools.islice(_chain_ids(), index + 1))[-1]


def read_query(argument: str | Path) -> Query:
    """Resolve a path (FASTA / AF3 JSON / YAML) or a bare sequence."""
    path = Path(argument).expanduser()
    if not _exists(path):
        text = str(argument).strip()
        if _SEQUENCE_ARGUMENT.fullmatch(text) and len(text) > 1:
            _announce_nucleic(text)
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
