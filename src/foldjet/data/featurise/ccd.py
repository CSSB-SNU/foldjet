"""Chemical components for featurisation: the CCD records, user overrides, glycan sets.

A component is a flat mmCIF mapping (``"_chem_comp_atom.atom_id": [...]``). The
featurisation reads atoms, elements, bonds and the ``_chem_comp`` header from it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from foldjet.data.constants import residue_names
from foldjet.data.featurise import cif

ATOM_ID = "_chem_comp_atom.atom_id"
TYPE_SYMBOL = "_chem_comp_atom.type_symbol"
BOND_1 = "_chem_comp_bond.atom_id_1"
BOND_2 = "_chem_comp_bond.atom_id_2"


class ChemComps(Mapping):
    """Read-only components by CCD code: the user's own entries win over the database's.

    ``glycans`` holds the glycan component codes (linking and other) the leaving-atom
    rules apply to.
    """

    def __init__(
        self,
        records: Mapping[str, Mapping[str, Sequence[str]]],
        user_ccd: str | None = None,
        glycans: Iterable[str] = (),
    ) -> None:
        overrides: dict[str, dict[str, tuple[str, ...]]] = {}
        if user_ccd is not None:
            if not user_ccd:
                message = "User CCD cannot be empty"
                raise ValueError(message)
            overrides = {
                code: {k: tuple(v) for k, v in block.items()}
                for code, block in cif.parse_blocks(user_ccd).items()
            }
        self._records = records
        self._overrides = overrides
        self.glycans = frozenset(glycans)
        self._cache: dict[tuple, Any] = {}

    @classmethod
    def from_database(cls, database: Any, user_ccd: str | None = None) -> ChemComps:
        """Return the components of a ``CCDDatabase`` plus the input's ``userCCD``."""
        sets = getattr(database, "chemical_component_sets", None) or {}
        glycans = {*sets.get("glycans_linking", ()), *sets.get("glycans_other", ())}
        return cls(database.component_records, user_ccd, glycans)

    def __getitem__(self, key: str) -> Mapping[str, Sequence[str]]:
        if key in self._overrides:
            return self._overrides[key]
        return self._records[key]

    def __contains__(self, key: object) -> bool:
        return key in self._overrides or key in self._records

    def __iter__(self) -> Iterator[str]:
        yield from self._overrides
        yield from (k for k in self._records if k not in self._overrides)

    def __len__(self) -> int:
        return len(set(self._overrides) | set(self._records))

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other

    def get(self, key: str, default: Any = None) -> Any:
        """Return the component, or ``default`` when the code is unknown."""
        try:
            return self[key]
        except KeyError:
            return default

    def cached(self, kind: str, key: Any, build: Any) -> Any:
        """``build()`` once per (kind, key) for this set of components."""
        slot = (kind, key)
        if slot not in self._cache:
            self._cache[slot] = build()
        return self._cache[slot]


def type_symbol(ccd: ChemComps, res_name: str, atom_name: str) -> str:
    """Return the element of one component atom, ``'?'`` when unknown."""
    component = ccd.get(res_name)
    if component is None:
        return "?"
    try:
        return component[TYPE_SYMBOL][list(component[ATOM_ID]).index(atom_name)]
    except (ValueError, IndexError, KeyError):
        return "?"


def all_atoms(ccd: ChemComps, res_name: str) -> dict[str, list[str]]:
    """Atoms, elements and bonds of a component in CCD order.

    UNK reads as GLY. Amino acids gain the N-terminal H3 (proline: H2 and H3)
    the CCD omits, bonded to N.
    """
    if res_name == residue_names.UNK:
        res_name = "GLY"
    component = ccd.get(res_name)
    if not component:
        message = f"Unknown residue type {res_name}"
        raise ValueError(message)
    atoms = {
        key: list(component.get(key, []))
        for key in (ATOM_ID, TYPE_SYMBOL, BOND_1, BOND_2)
    }
    if res_name == "PRO":
        extra = ["H2", "H3"]
    elif res_name in residue_names.PROTEIN_TYPES:
        extra = ["H3"]
    else:
        extra = []
    for name in extra:
        atoms[ATOM_ID].append(name)
        atoms[TYPE_SYMBOL].append("H")
        atoms[BOND_1].append("N")
        atoms[BOND_2].append(name)
    return atoms


def atom_names(ccd: ChemComps, res_name: str) -> frozenset[str]:
    """Return the atom names of a component (see ``all_atoms``)."""
    return ccd.cached(
        "atom_names", res_name, lambda: frozenset(all_atoms(ccd, res_name)[ATOM_ID])
    )


def first_non_leaving_atom(ccd: ChemComps, res_name: str) -> str:
    """Return the first component atom, skipping a leading (leaving) O1."""
    names = all_atoms(ccd, res_name)[ATOM_ID]
    first = names[0]
    if first == "O1" and len(names) > 1:
        first = names[1]
    return first


@dataclasses.dataclass(frozen=True, slots=True)
class ChemCompEntry:
    """One ``_chem_comp`` row; '?' marks a missing value, a SMILES may be None."""

    type: str
    name: str = "?"
    pdbx_synonyms: str = "?"
    formula: str = "?"
    formula_weight: str = "?"
    mon_nstd_flag: str = "?"
    pdbx_smiles: str | None = None

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if value is not None and not value:
                message = f"{field.name} value can't be an empty string."
                raise ValueError(message)


def _missing(value: str | None) -> bool:
    return not value or value in (".", "?")


def component_entry(
    ccd: ChemComps, res_name: str, *, smiles: bool
) -> ChemCompEntry | None:
    """Return the ``_chem_comp`` row of a CCD component (SMILES when asked)."""
    component = ccd.get(res_name)
    if component is None:
        return None

    def first(key: str) -> str:
        values = component[key]  # a component without the column is malformed
        return values[0] if values else ""

    type_ = first("_chem_comp.type")
    parent = first("_chem_comp.mon_nstd_parent_comp_id")
    if type_.lower() == "non-polymer":
        flag = "."
    elif parent == "?":
        flag = "y"
    else:
        flag = "n"
    canonical = fallback = ""
    for kind, descriptor, program in zip(
        component.get("_pdbx_chem_comp_descriptor.type", []),
        component.get("_pdbx_chem_comp_descriptor.descriptor", []),
        component.get("_pdbx_chem_comp_descriptor.program", []),
        strict=False,
    ):
        if kind == "SMILES_CANONICAL" and (
            not canonical or program == "OpenEye OEToolkits"
        ):
            canonical = descriptor
        if not fallback and kind == "SMILES":
            fallback = descriptor
    return ChemCompEntry(
        type=type_,
        name=first("_chem_comp.name"),
        pdbx_synonyms=first("_chem_comp.pdbx_synonyms"),
        formula=first("_chem_comp.formula"),
        formula_weight=first("_chem_comp.formula_weight"),
        mon_nstd_flag=flag,
        pdbx_smiles=(canonical or fallback or None) if smiles else None,
    )


def populate(
    ccd: ChemComps,
    entries: Mapping[str, ChemCompEntry],
    codes: Iterable[str] | None = None,
    *,
    smiles: bool = False,
) -> dict[str, ChemCompEntry]:
    """``entries`` completed from the CCD; values already given are kept."""
    chem_comp = dict(entries)
    for code in list(entries) if codes is None else codes:
        entry = component_entry(ccd, code, smiles=smiles)
        if entry is None:
            continue
        if code not in chem_comp:
            chem_comp[code] = entry
        else:
            given = {
                f.name: getattr(chem_comp[code], f.name)
                for f in dataclasses.fields(ChemCompEntry)
                if not _missing(getattr(chem_comp[code], f.name))
            }
            chem_comp[code] = dataclasses.replace(entry, **given)
    return chem_comp


def chem_comp_table(entries: Mapping[str, ChemCompEntry]) -> dict[str, list[str]]:
    """Return the ``_chem_comp`` columns: fields any entry sets, rows by code."""
    fields = [
        f.name
        for f in dataclasses.fields(ChemCompEntry)
        if any(getattr(e, f.name) for e in entries.values())
    ]
    table: dict[str, list[str]] = {}
    for code in sorted(entries):
        for field in fields:
            table.setdefault(f"_chem_comp.{field}", []).append(
                getattr(entries[code], field) or "?"
            )
    if entries:
        table["_chem_comp.id"] = sorted(entries)
    return table
