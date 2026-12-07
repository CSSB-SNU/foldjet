"""The fold query: chains, seeds, bonds and user chemistry, read from AF3-style JSON.

FoldJet's adapters hand the featuriser one JSON document per fold, in the
public AlphaFold 3 input format (dialect ``alphafold3``, versions 1 and 2): a
list of protein / RNA / DNA / ligand entries, the model seeds, optional
inter-residue bonds and an optional user CCD. This module reads that document
into immutable records and writes it back.
"""

from __future__ import annotations

import gzip
import json
import lzma
import re
import string
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from foldjet.data.constants import residue_names

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

DIALECT = "alphafold3"
VERSIONS = (1, 2)

#: A bonded atom: (chain id, 1-based residue number, atom name).
AtomRef = tuple[str, int, str]

_USER_CCD_KEYS = (
    "_chem_comp.id",
    "_chem_comp.name",
    "_chem_comp.type",
    "_chem_comp.formula",
    "_chem_comp.mon_nstd_parent_comp_id",
    "_chem_comp.pdbx_synonyms",
    "_chem_comp.formula_weight",
    "_chem_comp_atom.comp_id",
    "_chem_comp_atom.atom_id",
    "_chem_comp_atom.type_symbol",
    "_chem_comp_atom.charge",
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal",
    "_chem_comp_atom.pdbx_model_Cartn_y_ideal",
    "_chem_comp_atom.pdbx_model_Cartn_z_ideal",
    "_chem_comp_bond.atom_id_1",
    "_chem_comp_bond.atom_id_2",
    "_chem_comp_bond.value_order",
    "_chem_comp_bond.pdbx_aromatic_flag",
)


def _only(keys: Any, allowed: set[str]) -> None:
    if extra := set(keys) - allowed:
        message = f"Unexpected JSON keys in: {', '.join(sorted(extra))}"
        raise ValueError(message)


def _read(path: str, json_path: Path | None) -> str:
    """Read a (gzip / xz / zstd compressed) file, relative to the JSON file."""
    target = Path(path)
    if not target.is_absolute():
        if json_path is None:
            message = "json_path must be specified if path is not absolute."
            raise ValueError(message)
        target = (json_path.parent / target).resolve()
    raw = target.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw).decode()
    if raw[:6] == b"\xfd7zXZ\x00":
        return lzma.decompress(raw).decode()
    if raw[:4] == b"\x28\xb5\x2f\xfd":
        import zstandard  # noqa: PLC0415 - only for zstd files

        return zstandard.ZstdDecompressor().stream_reader(raw).read().decode()
    return raw.decode("utf-8")


def _inline_or_path(
    entry: Mapping[str, Any], key: str, json_path: Path | None
) -> str | None:
    text, path = entry.get(key), entry.get(key + "Path")
    if text and path:
        message = f"Only one of {key}/{key}Path can be set."
        raise ValueError(message)
    return _read(path, json_path) if path else text


def _check_changes(
    kind: str, sequence: str, changes: Sequence[tuple[str, int]]
) -> None:
    if not all(c.isalpha() for c in sequence):
        message = f'{kind} must contain only letters, got "{sequence}"'
        raise ValueError(message)
    if any(not 0 < position <= len(sequence) for _, position in changes):
        message = f"Invalid {kind} modification index: {list(changes)}"
        raise ValueError(message)
    if any(code.startswith("CCD_") for code, _ in changes):
        message = (
            f'{kind} modifications must not contain the "CCD_" prefix, '
            f"got {list(changes)}"
        )
        raise ValueError(message)


def _check_header(raw: Mapping[str, Any]) -> None:
    _only(raw, _TOP_KEYS)
    prefix = "AlphaFold 3 input JSON"
    message = None
    if "dialect" not in raw or "version" not in raw:
        message = f"{prefix} must contain `dialect` and `version` fields."
    elif raw["dialect"] != DIALECT:
        message = (
            f"{prefix} has unsupported dialect: {raw['dialect']}, expected {DIALECT}."
        )
    elif raw["version"] not in VERSIONS:
        message = (
            f"{prefix} has unsupported version: {raw['version']}, "
            f"expected one of {VERSIONS}."
        )
    elif "sequences" not in raw:
        message = f"{prefix} does not contain any sequences."
    elif not raw.get("modelSeeds"):
        message = f"{prefix} must specify at least one rng seed in `modelSeeds`."
    if message is not None:
        raise ValueError(message)


_TOP_KEYS = {
    "dialect",
    "version",
    "name",
    "modelSeeds",
    "sequences",
    "bondedAtomPairs",
    "userCCD",
}


def _ccd_codes(
    sequence: str,
    table: Mapping[str, str],
    unknown: str,
    changes: Sequence[tuple[str, int]],
) -> list[str]:
    codes = [table.get(letter, unknown) for letter in sequence]
    for code, position in changes:
        codes[position - 1] = code
    return codes


@dataclass(frozen=True)
class Template:
    """A structural template: an mmCIF and the query -> template residue map."""

    mmcif: str
    pairs: tuple[tuple[int, int], ...]

    @property
    def query_to_template_map(self) -> dict[int, int]:
        """Map query residue index to template residue index."""
        return dict(self.pairs)

    def __hash__(self) -> int:
        return hash((self.mmcif, tuple(sorted(self.pairs))))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Template) and (self.mmcif, sorted(self.pairs)) == (
            other.mmcif,
            sorted(other.pairs),
        )


@dataclass(frozen=True)
class ProteinChain:
    """A protein chain: one-letter sequence, PTMs (CCD code, 1-based position)."""

    id: str
    raw_sequence: str
    ptms: tuple[tuple[str, int], ...] = ()
    paired_msa: str | None = None
    unpaired_msa: str | None = None
    templates: tuple[Template, ...] | None = None
    kind: str = field(default="protein", init=False)

    def __post_init__(self) -> None:
        _check_changes("Protein", self.raw_sequence, self.ptms)

    def ccd_sequence(self) -> list[str]:
        """Return the CCD code of every residue, modifications applied."""
        return _ccd_codes(
            self.raw_sequence,
            residue_names.PROTEIN_COMMON_ONE_TO_THREE,
            residue_names.UNK,
            self.ptms,
        )

    @property
    def sequence(self) -> str:
        """One-letter sequence after the PTMs, ``X`` where a code has no letter."""
        return "".join(residue_names.one_letter(c, "X") for c in self.ccd_sequence())

    def content(self) -> tuple:
        """Return everything but the id (identical chains share it)."""
        return (
            self.raw_sequence,
            self.ptms,
            self.paired_msa,
            self.unpaired_msa,
            self.templates,
        )

    def filled(self) -> ProteinChain:
        """Return a copy with unset MSAs / templates made empty."""
        return replace(
            self,
            unpaired_msa=self.unpaired_msa or "",
            paired_msa=self.paired_msa or "",
            templates=self.templates or (),
        )

    def to_dict(self, ids: str | list[str]) -> dict:
        """Return the JSON entry of this chain under ``ids``."""
        templates = None
        if self.templates is not None:
            templates = [
                {
                    "mmcif": t.mmcif,
                    "queryIndices": [q for q, _ in t.pairs],
                    "templateIndices": [p for _, p in t.pairs] or None,
                }
                for t in self.templates
            ]
        return {
            "protein": {
                "id": ids,
                "sequence": self.raw_sequence,
                "modifications": [
                    {"ptmType": c, "ptmPosition": p} for c, p in self.ptms
                ],
                "unpairedMsa": self.unpaired_msa,
                "pairedMsa": self.paired_msa,
                "templates": templates,
            }
        }


@dataclass(frozen=True)
class RnaChain:
    """An RNA chain: one-letter sequence, modifications (CCD code, 1-based position)."""

    id: str
    raw_sequence: str
    modifications: tuple[tuple[str, int], ...] = ()
    unpaired_msa: str | None = None
    kind: str = field(default="rna", init=False)

    def __post_init__(self) -> None:
        _check_changes("RNA", self.raw_sequence, self.modifications)

    def ccd_sequence(self) -> list[str]:
        """Return the CCD code of every residue, modifications applied."""
        table = {r: r for r in residue_names.RNA_TYPES}
        return _ccd_codes(
            self.raw_sequence, table, residue_names.UNK_RNA, self.modifications
        )

    @property
    def sequence(self) -> str:
        """One-letter sequence after the modifications, ``N`` for no letter."""
        return "".join(residue_names.one_letter(c, "N") for c in self.ccd_sequence())

    def content(self) -> tuple:
        """Return everything but the id (identical chains share it)."""
        return (self.raw_sequence, self.modifications, self.unpaired_msa)

    def filled(self) -> RnaChain:
        """Return a copy with unset MSAs / templates made empty."""
        # The JSON writer of the checkpoints' pipeline stores the derived letters here.
        return replace(
            self, raw_sequence=self.sequence, unpaired_msa=self.unpaired_msa or ""
        )

    def to_dict(self, ids: str | list[str]) -> dict:
        """Return the JSON entry of this chain under ``ids``."""
        return {
            "rna": {
                "id": ids,
                "sequence": self.raw_sequence,
                "modifications": [
                    {"modificationType": c, "basePosition": p}
                    for c, p in self.modifications
                ],
                "unpairedMsa": self.unpaired_msa,
            }
        }


@dataclass(frozen=True)
class DnaChain:
    """A single DNA strand: one-letter sequence, modifications."""

    id: str
    raw_sequence: str
    modifications: tuple[tuple[str, int], ...] = ()
    kind: str = field(default="dna", init=False)

    def __post_init__(self) -> None:
        _check_changes("DNA", self.raw_sequence, self.modifications)

    def ccd_sequence(self) -> list[str]:
        """Return the CCD code of every residue, modifications applied."""
        return _ccd_codes(
            self.raw_sequence,
            residue_names.DNA_ONE_TO_CCD,
            residue_names.UNK_DNA,
            self.modifications,
        )

    @property
    def sequence(self) -> str:
        """One-letter sequence after the modifications, ``N`` for no letter."""
        return "".join(residue_names.one_letter(c, "N") for c in self.ccd_sequence())

    def content(self) -> tuple:
        """Return everything but the id (identical chains share it)."""
        return (self.raw_sequence, self.modifications)

    def filled(self) -> DnaChain:
        """Return a copy with unset MSAs / templates made empty."""
        return self

    def to_dict(self, ids: str | list[str]) -> dict:
        """Return the JSON entry of this chain under ``ids``."""
        return {
            "dna": {
                "id": ids,
                "sequence": self.raw_sequence,
                "modifications": [
                    {"modificationType": c, "basePosition": p}
                    for c, p in self.modifications
                ],
            }
        }


@dataclass(frozen=True)
class Ligand:
    """A ligand: CCD codes (several for a branched one) or a SMILES string."""

    id: str
    ccd_ids: tuple[str, ...] | None = None
    smiles: str | None = None
    kind: str = field(default="ligand", init=False)

    def __post_init__(self) -> None:
        if (self.ccd_ids is None) == (self.smiles is None):
            message = "Ligand must have one of CCD ID or SMILES set."
            raise ValueError(message)
        if self.smiles is not None:
            from rdkit import Chem  # noqa: PLC0415

            if not Chem.MolFromSmiles(self.smiles):
                message = f"Unable to make RDKit Mol from SMILES: {self.smiles}"
                raise ValueError(message)
        if self.ccd_ids is not None:
            object.__setattr__(self, "ccd_ids", tuple(self.ccd_ids))

    def content(self) -> tuple:
        """Return everything but the id (identical chains share it)."""
        return (self.ccd_ids, self.smiles)

    def filled(self) -> Ligand:
        """Return a copy with unset MSAs / templates made empty."""
        return self

    def to_dict(self, ids: str | list[str]) -> dict:
        """Return the JSON entry of this chain under ``ids``."""
        contents: dict[str, Any] = {"id": ids}
        if self.ccd_ids is not None:
            contents["ccdCodes"] = self.ccd_ids
        if self.smiles is not None:
            contents["smiles"] = self.smiles
        return {"ligand": contents}


Chain = ProteinChain | RnaChain | DnaChain | Ligand


def user_ccd_keys(text: str) -> set[str]:
    """``_category.item`` names of the first data block of a CIF text."""
    keys: set[str] = set()
    seen_block = False
    for line in text.splitlines():
        token = line.strip()
        if token.startswith("data_"):
            if seen_block:
                break
            seen_block = True
        elif token.startswith("_"):
            keys.add(token.split()[0])
    return keys


@dataclass(frozen=True)
class FoldInput:
    """One fold: name, chains in order, seeds, bonds and an optional user CCD."""

    name: str
    chains: tuple[Chain, ...]
    rng_seeds: tuple[int, ...]
    bonded_atom_pairs: tuple[tuple[AtomRef, AtomRef], ...] | None = None
    user_ccd: str | None = None

    def __post_init__(self) -> None:
        if not self.rng_seeds:
            message = "Input must have at least one RNG seed."
            raise ValueError(message)
        if not self.name.strip() or not self.sanitised_name():
            message = (
                "Input name must be non-empty and contain at least one valid"
                " character (letters, numbers, dots, dashes, underscores)."
            )
            raise ValueError(message)
        ids = [c.id for c in self.chains]
        if any(not i.isalpha() or i.islower() for i in ids):
            message = f"IDs must be upper case letters, got: {ids}"
            raise ValueError(message)
        if len(set(ids)) != len(ids):
            message = "Input JSON contains sequences with duplicate IDs."
            raise ValueError(message)
        if self.user_ccd is not None and (
            missing := set(_USER_CCD_KEYS) - user_ccd_keys(self.user_ccd)
        ):
            message = f"User-defined CCD is missing these keys: {missing}"
            raise ValueError(message)

    def of_kind(self, kind: str) -> list:
        """Return the chains of one kind (protein / rna / dna / ligand)."""
        return [c for c in self.chains if c.kind == kind]

    def sanitised_name(self) -> str:
        """Return the name as a file-name-safe string."""
        allowed = set(string.ascii_lowercase + string.digits + "_-.")
        return "".join(c for c in self.name.lower().replace(" ", "_") if c in allowed)

    def filled(self) -> FoldInput:
        """Return a copy with unset MSAs / templates made empty (custom, no rows)."""
        return replace(self, chains=tuple(c.filled() for c in self.chains))

    @classmethod
    def from_json(cls, text: str, json_path: Path | None = None) -> FoldInput:
        """Read the JSON text (paths in it relative to ``json_path``)."""
        return cls.from_dict(json.loads(text), json_path)

    @classmethod
    def from_dict(
        cls, raw: Mapping[str, Any], json_path: Path | None = None
    ) -> FoldInput:
        """Read the parsed JSON document (paths relative to ``json_path``)."""
        _check_header(raw)
        ids = [next(iter(s.values())).get("id") for s in raw["sequences"]]
        if not all(ids):
            message = "AlphaFold 3 input JSON contains sequences with unset IDs."
            raise ValueError(message)
        chains: list[Chain] = []
        for entry_ids, entry in zip(ids, raw["sequences"], strict=True):
            if len(entry) != 1:
                message = f"Chain {entry_ids} has more than 1 sequence."
                raise ValueError(message)
            names = entry_ids if isinstance(entry_ids, list) else [entry_ids]
            chains.extend(_chain(entry, name, json_path) for name in names)
        return cls(
            name=raw["name"],
            chains=tuple(chains),
            rng_seeds=tuple(int(s) for s in raw["modelSeeds"]),
            bonded_atom_pairs=_bonds(raw.get("bondedAtomPairs"), chains),
            user_ccd=raw.get("userCCD"),
        )

    def to_dict(self) -> dict:
        """Return the JSON document, identical chains merged under ids."""
        merged: dict[tuple, tuple[Chain, list[str]]] = {}
        for chain in self.chains:
            key = (chain.kind, chain.content())
            merged.setdefault(key, (chain, []))[1].append(chain.id)
        return {
            "dialect": DIALECT,
            "version": VERSIONS[-1],
            "name": self.name,
            "sequences": [
                c.to_dict(ids if len(ids) > 1 else ids[0]) for c, ids in merged.values()
            ],
            "modelSeeds": list(self.rng_seeds),
            "bondedAtomPairs": None
            if self.bonded_atom_pairs is None
            else [list(map(list, b)) for b in self.bonded_atom_pairs],
            "userCCD": self.user_ccd,
        }

    def to_json(self) -> str:
        """Return the JSON text, index lists on one line."""
        text = json.dumps(self.to_dict(), indent=2)
        # Index lists on one line each.
        return re.sub(
            r'("(?:queryIndices|templateIndices)": \[)([\s\n\d,]+)(\],?)',
            lambda m: m[1] + re.sub(r"\n\s+", " ", m[2].strip()) + m[3],
            text,
        )


def _chain(entry: Mapping[str, Any], chain_id: str, json_path: Path | None) -> Chain:
    if "protein" in entry:
        body = entry["protein"]
        _only(
            body,
            {
                "id",
                "sequence",
                "modifications",
                "unpairedMsa",
                "unpairedMsaPath",
                "pairedMsa",
                "pairedMsaPath",
                "templates",
            },
        )
        templates = None
        if body.get("templates") is not None:
            templates = []
            for raw in body["templates"]:
                mmcif = _inline_or_path(raw, "mmcif", json_path)
                pairs = tuple(zip(raw["queryIndices"], raw["templateIndices"]))  # noqa: B905 - as written by the format
                templates.append(
                    Template(mmcif=mmcif, pairs=tuple(dict(pairs).items()))
                )
            templates = tuple(templates)
        return ProteinChain(
            id=chain_id,
            raw_sequence=body["sequence"],
            ptms=tuple(
                (m["ptmType"], m["ptmPosition"]) for m in body.get("modifications", [])
            ),
            paired_msa=_inline_or_path(body, "pairedMsa", json_path),
            unpaired_msa=_inline_or_path(body, "unpairedMsa", json_path),
            templates=templates,
        )
    if "rna" in entry:
        body = entry["rna"]
        _only(
            body, {"id", "sequence", "unpairedMsa", "unpairedMsaPath", "modifications"}
        )
        return RnaChain(
            id=chain_id,
            raw_sequence=body["sequence"],
            modifications=tuple(
                (m["modificationType"], m["basePosition"])
                for m in body.get("modifications", [])
            ),
            unpaired_msa=_inline_or_path(body, "unpairedMsa", json_path),
        )
    if "dna" in entry:
        body = entry["dna"]
        _only(body, {"id", "sequence", "modifications"})
        return DnaChain(
            id=chain_id,
            raw_sequence=body["sequence"],
            modifications=tuple(
                (m["modificationType"], m["basePosition"])
                for m in body.get("modifications", [])
            ),
        )
    if "ligand" in entry:
        body = entry["ligand"]
        _only(body, {"id", "ccdCodes", "smiles"})
        if body.get("ccdCodes") and body.get("smiles"):
            message = (
                "Ligand cannot have both CCD code and SMILES set at the same time, "
                f"got {body}"
            )
            raise ValueError(message)
        if "ccdCodes" in body:
            return Ligand(id=chain_id, ccd_ids=tuple(body["ccdCodes"]))
        if "smiles" in body:
            return Ligand(id=chain_id, smiles=body["smiles"])
        message = f"Unknown ligand type: {body}"
        raise ValueError(message)
    message = f"Unknown sequence type: {entry}"
    raise ValueError(message)


def _bonds(
    raw: Any, chains: Sequence[Chain]
) -> tuple[tuple[AtomRef, AtomRef], ...] | None:
    if not raw:
        return None
    ids = {c.id for c in chains}
    smiles = {c.id for c in chains if c.kind == "ligand" and c.smiles is not None}
    bonds = []
    for bond in raw:
        if len(bond) != 2:  # noqa: PLR2004 - a bond has two ends
            message = f"Bond {bond} must have 2 atoms, got {len(bond)}."
            raise ValueError(message)
        for atom in bond:
            if [type(part) for part in atom] != [str, int, str]:
                message = (
                    f"Atom {atom} in bond {bond} must have 3 components: "
                    "(chain_id: str, res_id: int, atom_name: str)."
                )
                raise ValueError(message)
        if bond[0][0] not in ids or bond[1][0] not in ids:
            message = f"Invalid chain ID(s) in bond {bond}"
            raise ValueError(message)
        if bond[0][1] <= 0 or bond[1][1] <= 0:
            message = f"Invalid residue ID(s) in bond {bond}"
            raise ValueError(message)
        for atom in bond:
            if atom[0] in smiles:
                message = f"Bond {bond} involves an unsupported SMILES ligand {atom[0]}"
                raise ValueError(message)
        bonds.append((tuple(bond[0]), tuple(bond[1])))
    return tuple(bonds)
