"""mmCIF files in the shape atomworks' ``to_cif_file`` writes them, without atomworks or biotite.

``to_cif_text`` / ``to_cif_file`` take a :class:`foldjet.data.structure.atomarray.AtomArray` (or any object
with the same attribute surface: annotation columns, ``coord``, ``bonds``, ``box``) and produce the
same bytes as ``atomworks.io.utils.io_utils.to_cif_file`` for the default arguments and the usual
variants (``include_entity_categories``, ``include_chem_comp``, ``include_nan_coords``,
``extra_fields``, ``extra_categories``, ``chain_disambiguation``, ``save_standard_annotations``).

The block, in atomworks' order: ``_entry``; ``_entity`` / ``_entity_poly`` / ``_entity_poly_seq``;
``_chem_comp``; ``_struct_conn`` (inter-residue bonds); ``_chem_comp_bond``; ``_atom_site`` (standard
columns, the scalar standard annotations, ``atom_array_index``, coordinates, model number, id);
``_cell``; the 0-body / non-scalar 1-body / 2-body standard annotations as ``idx*``/``val*``
categories; ``_chem_comp_atom``.

Standard annotations (conditions, ``atomize`` ...) are a registry owned by ``structure/plus.py``;
here they arrive as ``standard_annotations``: a sequence of :class:`StandardAnnotationValue` in registry
order (or the array's ``standard_annotations()`` method, if it has one).

Component data (chem_comp type, ideal coordinates, bonds, one-letter codes) comes from a
:class:`CcdSource`; :class:`NativeCcd` reads a CCD ``components.cif`` through :class:`CcdIndex`.

Ported constant tables (atomworks / biotite values, own code around them): the chemical component type
groups (``_AA_LIKE`` ...), ``ChainType`` numbering and mmCIF strings, the standard residue lists, the
canonical-link residue list, the bond order <-> bond type tables, and the element table used for numeric
element symbols.
"""

from __future__ import annotations

import ctypes as C
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Protocol

import numpy as np

from foldjet.config import get_config
from foldjet.data.structure._lib import lib, ptr
from foldjet.data.structure.atomarray import AtomArray, BondList, BondType

__all__ = [
    "CcdSource",
    "CcdTemplate",
    "NativeCcd",
    "StandardAnnotationValue",
    "to_cif_file",
    "to_cif_text",
]

logger = logging.getLogger("foldjet.data.structure.cif_out")

# --------------------------------------------------------------------------------------------
# ported constant tables
# --------------------------------------------------------------------------------------------
#: ``_entry.date`` / ``_entry.time`` of every file written here: constants, so the same seed gives byte-identical files.
ENTRY_DATE = "1970-01-01"
ENTRY_TIME = "00:00:00"

_L_PEP = (
    "L-BETA-PEPTIDE, C-GAMMA LINKING",
    "L-GAMMA-PEPTIDE, C-DELTA LINKING",
    "L-PEPTIDE COOH CARBOXY TERMINUS",
    "L-PEPTIDE NH3 AMINO TERMINUS",
    "L-PEPTIDE LINKING",
)
_D_PEP = (
    "D-BETA-PEPTIDE, C-GAMMA LINKING",
    "D-GAMMA-PEPTIDE, C-DELTA LINKING",
    "D-PEPTIDE COOH CARBOXY TERMINUS",
    "D-PEPTIDE NH3 AMINO TERMINUS",
    "D-PEPTIDE LINKING",
)
_AA_LIKE = frozenset((*_L_PEP, *_D_PEP, "PEPTIDE LINKING", "PEPTIDE-LIKE"))
_POLYPEPTIDE_L = frozenset(_L_PEP)
_POLYPEPTIDE_D = frozenset(_D_PEP)
_RNA_LIKE = frozenset(
    (
        "L-RNA LINKING",
        "RNA OH 3 PRIME TERMINUS",
        "RNA OH 5 PRIME TERMINUS",
        "RNA LINKING",
    )
)
_DNA_LIKE = frozenset(
    (
        "DNA OH 3 PRIME TERMINUS",
        "DNA OH 5 PRIME TERMINUS",
        "DNA LINKING",
        "L-DNA LINKING",
    )
)
_NA_LIKE = _RNA_LIKE | _DNA_LIKE
_STANDARD_AA = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
)
_STANDARD_RNA = ("A", "C", "G", "U")
_STANDARD_DNA = ("DA", "DC", "DG", "DT")
_STANDARD_NA = _STANDARD_RNA + _STANDARD_DNA
_STANDARD_POLYMER = _STANDARD_AA + _STANDARD_RNA + _STANDARD_DNA
_CANONICAL_LINK_RESIDUES = (
    *_STANDARD_AA,
    "PYL",
    "SEC",
    "A",
    "DA",
    "G",
    "DG",
    "C",
    "DC",
    "U",
    "DT",
)
_STANDARD_CIF_ANNOTATIONS = frozenset(
    (
        "atom_name",
        "ins_code",
        "element",
        "atom_id",
        "b_factor",
        "chain_id",
        "res_id",
        "res_name",
        "altloc_id",
        "occupancy",
        "charge",
        "hetero",
    )
)
_ALTLOC_DEFAULT_IDS = (".", "?", " ", "")
_RESERVED_EXTRA = (
    "hetero",
    "element",
    "atom_name",
    "res_name",
    "chain_id",
    "res_id",
    "ins_code",
    "atom_id",
    "b_factor",
    "occupancy",
    "charge",
)
_ELEMENTS = [
    "H",
    "HE",
    "LI",
    "BE",
    "B",
    "C",
    "N",
    "O",
    "F",
    "NE",
    "NA",
    "MG",
    "AL",
    "SI",
    "P",
    "S",
    "CL",
    "AR",
    "K",
    "CA",
    "SC",
    "TI",
    "V",
    "CR",
    "MN",
    "FE",
    "CO",
    "NI",
    "CU",
    "ZN",
    "GA",
    "GE",
    "AS",
    "SE",
    "BR",
    "KR",
    "RB",
    "SR",
    "Y",
    "ZR",
    "NB",
    "MO",
    "TC",
    "RU",
    "RH",
    "PD",
    "AG",
    "CD",
    "IN",
    "SN",
    "SB",
    "TE",
    "I",
    "XE",
    "CS",
    "BA",
    "LA",
    "CE",
    "PR",
    "ND",
    "PM",
    "SM",
    "EU",
    "GD",
    "TB",
    "DY",
    "HO",
    "ER",
    "TM",
    "YB",
    "LU",
    "HF",
    "TA",
    "W",
    "RE",
    "OS",
    "IR",
    "PT",
    "AU",
    "HG",
    "TL",
    "PB",
    "BI",
    "PO",
    "AT",
    "RN",
    "FR",
    "RA",
    "AC",
    "TH",
    "PA",
    "U",
    "NP",
    "PU",
    "AM",
    "CM",
    "BK",
    "CF",
    "ES",
    "FM",
    "MD",
    "NO",
    "LR",
    "RF",
    "DB",
    "SG",
    "BH",
    "HS",
    "MT",
    "DS",
    "RG",
    "CN",
    "NH",
    "FL",
    "MC",
    "LV",
    "TS",
    "OG",
]
_NUMBER_TO_ELEMENT = {
    **{i + 1: e for i, e in enumerate(_ELEMENTS)},
    **{str(i + 1): e for i, e in enumerate(_ELEMENTS)},
    0: "X",
    "0": "X",
}

# bond order tables (chem_comp_bond value_order + aromatic flag <-> BondType)
_ORDER_TO_TYPE = {
    ("SING", "N"): BondType.SINGLE,
    ("DOUB", "N"): BondType.DOUBLE,
    ("TRIP", "N"): BondType.TRIPLE,
    ("QUAD", "N"): BondType.QUADRUPLE,
    ("SING", "Y"): BondType.AROMATIC_SINGLE,
    ("DOUB", "Y"): BondType.AROMATIC_DOUBLE,
    ("TRIP", "Y"): BondType.AROMATIC_TRIPLE,
    ("AROM", "Y"): BondType.AROMATIC,
}
_TYPE_TO_ORDER = {v: k for k, v in _ORDER_TO_TYPE.items()}
_STRUCT_CONN_ORDER = {
    BondType.SINGLE: "sing",
    BondType.DOUBLE: "doub",
    BondType.TRIPLE: "trip",
    BondType.QUADRUPLE: "quad",
    BondType.AROMATIC_SINGLE: "sing",
    BondType.AROMATIC_DOUBLE: "doub",
    BondType.AROMATIC_TRIPLE: "trip",
    BondType.ANY: "",
    BondType.AROMATIC: "",
    BondType.COORDINATION: "",
}


class ChainType(IntEnum):
    """atomworks' ``ChainType`` numbering."""

    CYCLIC_PSEUDO_PEPTIDE = 0
    OTHER_POLYMER = 1
    PEPTIDE_NUCLEIC_ACID = 2
    DNA = 3
    DNA_RNA_HYBRID = 4
    POLYPEPTIDE_D = 5
    POLYPEPTIDE_L = 6
    RNA = 7
    NON_POLYMER = 8
    WATER = 9
    BRANCHED = 10
    MACROLIDE = 11

    @property
    def mmcif(self) -> str:
        return _CHAIN_MMCIF[self]

    def is_polymer(self) -> bool:
        return self.value <= 7

    def is_protein(self) -> bool:
        return self in (
            ChainType.POLYPEPTIDE_D,
            ChainType.POLYPEPTIDE_L,
            ChainType.CYCLIC_PSEUDO_PEPTIDE,
        )

    def is_nucleic_acid(self) -> bool:
        return self in (ChainType.DNA, ChainType.RNA, ChainType.DNA_RNA_HYBRID)

    def entity_type(self) -> str:
        return "polymer" if self.is_polymer() else _CHAIN_MMCIF[self]

    @staticmethod
    def as_enum(value: object) -> ChainType:
        if isinstance(value, ChainType):
            return value
        if isinstance(value, str | np.str_):
            return _CHAIN_FROM_STRING[str(value).upper()]
        if isinstance(value, int | np.integer):
            return ChainType(int(value))
        message = f"Invalid chain type: {value!r}"
        raise ValueError(message)


_CHAIN_MMCIF = {
    ChainType.CYCLIC_PSEUDO_PEPTIDE: "cyclic-pseudo-peptide",
    ChainType.OTHER_POLYMER: "other",
    ChainType.PEPTIDE_NUCLEIC_ACID: "peptide nucleic acid",
    ChainType.DNA: "polydeoxyribonucleotide",
    ChainType.DNA_RNA_HYBRID: "polydeoxyribonucleotide/polyribonucleotide hybrid",
    ChainType.POLYPEPTIDE_D: "polypeptide(D)",
    ChainType.POLYPEPTIDE_L: "polypeptide(L)",
    ChainType.RNA: "polyribonucleotide",
    ChainType.BRANCHED: "branched",
    ChainType.MACROLIDE: "macrolide",
    ChainType.NON_POLYMER: "non-polymer",
    ChainType.WATER: "water",
}
_CHAIN_FROM_STRING = {v.upper(): k for k, v in _CHAIN_MMCIF.items()}


# --------------------------------------------------------------------------------------------
# component source
# --------------------------------------------------------------------------------------------
@dataclass
class CcdTemplate:
    """One chemical component: what the chem_comp categories and the sequence letters need."""

    code: str
    chem_type: str  # upper case; "" when unknown
    atom_names: np.ndarray = field(default_factory=lambda: np.zeros(0, "U6"))
    elements: np.ndarray = field(default_factory=lambda: np.zeros(0, "U2"))
    charge: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))
    aromatic: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    leaving: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    coord: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    bonds: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), np.int64)
    )  # canonical (low, high, type)
    one_letter: str | None = None  # a valid single-letter code, else None


class CcdSource(Protocol):
    """Anything that gives component templates by code (``None`` for an unknown code)."""

    def get(self, code: str) -> CcdTemplate | None: ...


class NativeCcd:
    """Templates read from a CCD ``components.cif`` through the native block index."""

    def __init__(self, source: object) -> None:
        from foldjet.data.structure.ccd import CcdIndex

        self._index = source if isinstance(source, CcdIndex) else CcdIndex(source)  # type: ignore[arg-type]
        self._cache: dict[str, CcdTemplate | None] = {}

    def get(self, code: str) -> CcdTemplate | None:
        if code in self._cache:
            return self._cache[code]
        out = self._build(code) if code in self._index else None
        self._cache[code] = out
        return out

    def chem_comp_row(self, code: str) -> dict[str, str] | None:
        """Raw ``chem_comp`` text values (id, type, name, pdbx_synonyms, formula, formula_weight) or None."""
        if code not in self._index:
            return None
        block = self._index.block(code)
        return {
            k: block.text("chem_comp", k)
            for k in (
                "id",
                "type",
                "name",
                "pdbx_synonyms",
                "formula",
                "formula_weight",
            )
        }

    def _build(self, code: str) -> CcdTemplate:
        block = self._index.block(code)
        field_name = (
            "type"
            if block.has("chem_comp", "type")
            else ("pdbx_type" if block.has("chem_comp", "pdbx_type") else "")
        )
        chem_type = (
            block.text("chem_comp", field_name).upper() if field_name else "OTHER"
        )
        one = None
        if block.has("chem_comp", "one_letter_code") and block.has(
            "chem_comp", "three_letter_code"
        ):
            o = block.text("chem_comp", "one_letter_code")
            t = block.text("chem_comp", "three_letter_code")
            if len(o) == 1 and o != "?" and t != "?":
                one = o
        if "chem_comp_atom" not in block:
            return CcdTemplate(code, chem_type, one_letter=one)
        c = "chem_comp_atom"
        names = block.strings(c, "atom_id")
        n = len(names)

        def flag(item: str) -> np.ndarray:
            return (
                block.strings(c, item) == "Y"
                if block.has(c, item)
                else np.zeros(n, bool)
            )

        charge = (
            block.ints(c, "charge", null=0).astype(np.int8)
            if block.has(c, "charge")
            else np.zeros(n, np.int8)
        )
        coord = np.full((n, 3), np.nan, np.float32)
        have = False
        kinds = (
            (
                "pdbx_model_Cartn_x_ideal",
                "pdbx_model_Cartn_y_ideal",
                "pdbx_model_Cartn_z_ideal",
                c,
            ),
            ("model_Cartn_x", "model_Cartn_y", "model_Cartn_z", c),
            (
                "Cartn_x_rdkit",
                "Cartn_y_rdkit",
                "Cartn_z_rdkit",
                "pdbe_chem_comp_rdkit_conformer",
            ),
        )
        for kx, ky, kz, cat in kinds:
            if cat not in block or not all(block.has(cat, k) for k in (kx, ky, kz)):
                continue
            if cat != c and not np.array_equal(block.strings(cat, "atom_id"), names):
                continue
            cand = np.stack(
                [np.nan_to_num(block.floats(cat, k), nan=0.0) for k in (kx, ky, kz)],
                axis=1,
            ).astype(np.float32)
            if np.all(cand == 0) or np.all(np.isnan(cand)):
                continue
            coord, have = cand, True
            break
        if not have and n != 1:
            logger.debug("no suitable coordinates for %s", code)
        bonds = np.zeros((0, 3), np.int64)
        if "chem_comp_bond" in block:
            b = "chem_comp_bond"
            a1, a2 = block.strings(b, "atom_id_1"), block.strings(b, "atom_id_2")
            order = np.char.upper(block.strings(b, "value_order"))
            arom = block.strings(b, "pdbx_aromatic_flag")
            bonds = _template_bonds(names, a1, a2, order, arom)
        return CcdTemplate(
            code,
            chem_type,
            names,
            block.strings(c, "type_symbol"),
            charge,
            flag("pdbx_aromatic_flag"),
            flag("pdbx_leaving_atom_flag"),
            coord,
            bonds,
            one,
        )


def _template_bonds(
    names: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    order: np.ndarray,
    arom: np.ndarray,
) -> np.ndarray:
    """Bond rows of a template: dict by (atom, atom) keeps the last entry; all name matches are bonded."""
    table: dict[tuple[str, str], int] = {}
    for x, y, o, f in zip(
        a1.tolist(), a2.tolist(), order.tolist(), arom.tolist(), strict=True
    ):
        table[x, y] = int(_ORDER_TO_TYPE.get((o, f), BondType.ANY))
    where: dict[str, list[int]] = {}
    for i, nm in enumerate(names.tolist()):
        where.setdefault(nm, []).append(i)
    rows = [
        (i, j, t)
        for (x, y), t in table.items()
        for i in where.get(x, ())
        for j in where.get(y, ())
    ]
    if not rows:
        return np.zeros((0, 3), np.int64)
    return BondList(len(names), np.array(rows, np.int64)).as_array()


# --------------------------------------------------------------------------------------------
# standard annotations
# --------------------------------------------------------------------------------------------
@dataclass
class StandardAnnotationValue:
    """One registered standard annotation present on the structure.

    ``value`` is an array for ``n_body`` 0 (0-d) and 1 (shape ``(N,)`` or ``(N, k)``); for 2 it is
    ``(pairs [K, 2], values [K] or [K, m])``.
    """

    full_name: str
    n_body: int
    value: object


# --------------------------------------------------------------------------------------------
# native typed looped serialiser
# --------------------------------------------------------------------------------------------
class _OutCol(C.Structure):
    _fields_ = (
        ("kind", C.c_int32),
        ("pad", C.c_int32),
        ("width", C.c_int64),
        ("data", C.c_void_p),
        ("mask", C.c_void_p),
    )


_PROTO_SET = False


def _proto() -> None:
    global _PROTO_SET  # noqa: PLW0603
    if not _PROTO_SET:
        fn = lib().fj_out_looped
        fn.restype = C.c_size_t
        fn.argtypes = [
            C.c_void_p,
            C.c_int,
            C.c_size_t,
            C.c_void_p,
            C.c_size_t,
            C.POINTER(C.c_size_t),
        ]
        _PROTO_SET = True


def _typed(arr: np.ndarray) -> tuple[int, int, np.ndarray]:
    """``(kind, width, contiguous array)`` for the native writer."""
    a = np.asarray(arr)
    k = a.dtype.kind
    if k == "U":
        a = np.ascontiguousarray(a)
        return 0, a.dtype.itemsize // 4, a
    if k == "S":
        a = np.ascontiguousarray(a.astype(str))
        return 0, a.dtype.itemsize // 4, a
    if k == "O":
        a = np.ascontiguousarray(a.astype(str))
        return 0, a.dtype.itemsize // 4, a
    if k == "b":
        return 5, 0, np.ascontiguousarray(a.astype(np.uint8))
    if k == "i":
        if a.dtype.itemsize <= 4:
            return 1, 0, np.ascontiguousarray(a.astype(np.int32))
        return 2, 0, np.ascontiguousarray(a.astype(np.int64))
    if k == "u":
        if a.dtype.itemsize == 1:
            return 6, 0, np.ascontiguousarray(a)
        if a.dtype.itemsize <= 2:
            return 1, 0, np.ascontiguousarray(a.astype(np.int32))
        return 2, 0, np.ascontiguousarray(a.astype(np.int64))
    if k == "f":
        if a.dtype.itemsize == 4:
            return 3, 0, np.ascontiguousarray(a)
        if a.dtype.itemsize == 8:
            return 4, 0, np.ascontiguousarray(a)
    message = f"unsupported column dtype {a.dtype}"
    raise TypeError(message)


# a column: (values, mask or None); mask 1 -> '.', 2 -> '?' (string columns only)
Column = tuple[np.ndarray, "np.ndarray | None"]


def _looped(columns: Sequence[Column]) -> bytes:
    """The rows of a loop (one line per row, final newline)."""
    _proto()
    n = len(columns[0][0])
    arrs, structs = [], (_OutCol * len(columns))()
    for i, (values, mask) in enumerate(columns):
        kind, width, a = _typed(values)
        m = None
        if mask is not None:
            if kind != 0:
                message = "mask on a non-string column"
                raise TypeError(message)
            m = np.ascontiguousarray(mask, np.uint8)
        arrs += [a, m]
        structs[i] = _OutCol(kind, 0, width, ptr(a), ptr(m) if m is not None else None)
    cap = max(1 << 16, n * 32 * len(columns))
    need = C.c_size_t()
    while True:
        out = np.empty(cap, np.uint8)
        written = lib().fj_out_looped(
            structs, len(columns), n, ptr(out), cap, C.byref(need)
        )
        if written == 2**64 - 2:
            cap = need.value
            continue
        if written == 2**64 - 1:
            message = "unsupported column kind"
            raise TypeError(message)
        return out[:written].tobytes()


def _escape(value: str) -> str:
    if "\n" in value or ("'" in value and '"' in value):
        return "\n;" + value + "\n;\n"
    if len(value) == 0:
        return "''"
    if value[0] == "_":
        return "'" + value + "'"
    if "'" in value:
        return '"' + value + '"'
    if '"' in value or " " in value or "\t" in value:
        return "'" + value + "'"
    return value


def _item_text(values: np.ndarray, mask: np.ndarray | None) -> str:
    v = np.asarray(values)
    if mask is not None and mask[0] == 1:
        return "."
    if mask is not None and mask[0] == 2:
        return "?"
    return str(v.astype(str)[0]) if v.dtype.kind != "U" else str(v[0])


def _category(name: str, columns: dict[str, Column]) -> bytes:
    """A category's text (``_name.key`` lines or a loop), followed by ``#``."""
    keys = list(columns)
    n = len(next(iter(columns.values()))[0])
    if n == 1:
        names = [f"_{name}.{k}" for k in keys]
        req = max(len(x) for x in names) + 3
        lines = [
            (x.ljust(req) + _escape(_item_text(*columns[k]))).strip()
            for x, k in zip(names, keys, strict=True)
        ]
        return ("\n".join([*lines, ""]) + "#\n").encode()
    head = "loop_\n" + "".join(f"_{name}.{k} \n" for k in keys)
    return head.encode() + _looped([columns[k] for k in keys]) + b"#\n"


def _str(values: Sequence[str] | np.ndarray) -> Column:
    return np.asarray(values, dtype=str), None


# --------------------------------------------------------------------------------------------
# helpers on arrays
# --------------------------------------------------------------------------------------------
def _residue_starts(arr: object, *, extra: Sequence[str] = ()) -> np.ndarray:
    """Indices where one of ``chain_id, res_id, ins_code (+extra)`` changes."""
    n = len(arr.coord)  # type: ignore[attr-defined]
    if n == 0:
        return np.zeros(0, np.int64)
    change = np.zeros(n, bool)
    change[0] = True
    for name in ("chain_id", "res_id", "ins_code", *extra):
        col = arr.get_annotation(name)  # type: ignore[attr-defined]
        change[1:] |= col[1:] != col[:-1]
    return np.flatnonzero(change)


def _biotite_residue_starts(arr: object) -> np.ndarray:
    extra = ["sym_id"] if "sym_id" in arr.get_annotation_categories() else []  # type: ignore[attr-defined]
    return _residue_starts(arr, extra=extra)


def _atomworks_residue_starts(arr: object) -> np.ndarray:
    extra = (
        ["transformation_id"]
        if "transformation_id" in arr.get_annotation_categories()
        else []
    )  # type: ignore[attr-defined]
    return _residue_starts(arr, extra=extra)


def _residue_index(starts: np.ndarray, n: int) -> np.ndarray:
    flag = np.zeros(n, np.int64)
    flag[starts] = 1
    return np.cumsum(flag) - 1


def _first_index(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(sorted unique values, index of the first occurrence)``."""
    uniq, first = np.unique(values, return_index=True)
    return uniq, first


# --------------------------------------------------------------------------------------------
# chain info / entities
# --------------------------------------------------------------------------------------------
class _Chem:
    """Per-call component lookups (types, one-letter maps) with caching."""

    def __init__(
        self, ccd: CcdSource, overrides: dict[str, CcdTemplate] | None
    ) -> None:
        self.ccd = ccd
        self.over = overrides or {}
        self._t: dict[str, CcdTemplate | None] = {}

    def template(self, code: str) -> CcdTemplate | None:
        if code not in self._t:
            self._t[code] = self.over.get(code.upper()) or self.ccd.get(code)
        return self._t[code]

    def chem_type(self, code: str, atom_names: set[str] | None = None) -> str:
        t = self.template(code)
        if t is not None and t.chem_type:
            return t.chem_type
        if atom_names is not None:
            if {"N", "CA", "C"} <= atom_names:
                return "L-PEPTIDE LINKING"
            if {"O3'", "P"} <= atom_names:
                return "RNA LINKING" if "O2'" in atom_names else "DNA LINKING"
            return "NON-POLYMER"
        return "OTHER"

    def one_letter(self, code: str, chain_type: ChainType, *, closest: bool) -> str:
        if code == "<G>":
            return "-"
        t = self.template(code)
        if chain_type.is_protein():
            ok = (
                t is not None
                and t.one_letter
                and t.chem_type in _AA_LIKE
                and (closest or code in _STANDARD_AA)
            )
            return t.one_letter if ok else "X"  # type: ignore[union-attr,return-value]
        if chain_type.is_nucleic_acid():
            ok = (
                t is not None
                and t.one_letter
                and t.chem_type in _NA_LIKE
                and (closest or code in _STANDARD_NA)
            )
            return t.one_letter if ok else "N"  # type: ignore[union-attr,return-value]
        return "X"

    def infer_chain_type(self, names: Sequence[str]) -> ChainType:
        counts = {"aa": 0, "d": 0, "l": 0, "dna": 0, "rna": 0, "non": 0}
        uniq, cnt = np.unique(np.asarray(names), return_counts=True)
        for nm, k in zip(uniq.tolist(), cnt.tolist(), strict=True):
            ct = self.chem_type(nm)
            if ct in _AA_LIKE:
                counts["aa"] += k
                if ct in _POLYPEPTIDE_D:
                    counts["d"] += k
                elif ct in _POLYPEPTIDE_L:
                    counts["l"] += k
            elif ct in _RNA_LIKE:
                counts["rna"] += k
            elif ct in _DNA_LIKE:
                counts["dna"] += k
            else:
                counts["non"] += k
        if counts["rna"] > 0 and counts["dna"] > 0:
            return ChainType.DNA_RNA_HYBRID
        if counts["l"] > 0 or counts["d"] > 0:
            return (
                ChainType.POLYPEPTIDE_L
                if counts["l"] >= counts["d"]
                else ChainType.POLYPEPTIDE_D
            )
        if counts["aa"] > 0:
            return ChainType.POLYPEPTIDE_L
        if counts["rna"] > 0:
            return ChainType.RNA
        if counts["dna"] > 0:
            return ChainType.DNA
        if counts["non"] > 0:
            return ChainType.NON_POLYMER
        message = f"Could not infer chain type from residue names: {list(names)}"
        raise ValueError(message)


def _chain_info(arr: object, chem: _Chem) -> dict[str, dict]:
    """Per chain (in order of appearance): chain type, residue ids / names, label entity, sequences."""
    cats = arr.get_annotation_categories()  # type: ignore[attr-defined]
    if "transformation_id" in cats:
        tid = arr.get_annotation("transformation_id")  # type: ignore[attr-defined]
        keep = np.flatnonzero(tid == tid[0])
    else:
        keep = None

    def col(name: str) -> np.ndarray:
        v = arr.get_annotation(name)  # type: ignore[attr-defined]
        return v if keep is None else v[keep]

    starts = _atomworks_residue_starts(_View(arr, keep))
    chain = col("chain_id")
    chains_at = chain[starts]
    res_ids, res_names, hetero = (
        col("res_id")[starts],
        col("res_name")[starts],
        col("hetero")[starts],
    )
    uniq, first = np.unique(chains_at, return_index=True)
    order = uniq[np.argsort(first)]
    info: dict[str, dict] = {}
    for cid in order.tolist():
        sel = chains_at == cid
        seq = res_names[sel]
        if "chain_type" not in cats:
            ct = (
                ChainType.NON_POLYMER
                if np.all(hetero[sel])
                else chem.infer_chain_type(seq.tolist())
            )
        else:
            first_atom = int(np.flatnonzero(chain == cid)[0])
            ct = ChainType.as_enum(col("chain_type")[first_atom])
        entry = {
            "chain_type": ct,
            "is_polymer": ct.is_polymer(),
            "res_id": res_ids[sel].tolist(),
            "res_name": seq.tolist(),
        }
        if "label_entity_id" in cats:
            first_atom = int(np.flatnonzero(chain == cid)[0])
            entry["label_entity"] = str(col("label_entity_id")[first_atom])
        if ct.is_polymer():
            names = entry["res_name"]
            entry["noncanon"] = "".join(
                chem.one_letter(r, ct, closest=False) for r in names
            )
            entry["canon"] = "".join(
                chem.one_letter(r, ct, closest=True) for r in names
            )
        info[cid] = entry
    return info


class _View:
    """Minimal annotation view (a subset of rows) for the residue-start helpers."""

    def __init__(self, arr: object, keep: np.ndarray | None) -> None:
        self._a, self._k = arr, keep
        self.coord = arr.coord if keep is None else arr.coord[keep]  # type: ignore[attr-defined]

    def get_annotation_categories(self) -> list[str]:
        return self._a.get_annotation_categories()  # type: ignore[attr-defined,no-any-return]

    def get_annotation(self, name: str) -> np.ndarray:
        v = self._a.get_annotation(name)  # type: ignore[attr-defined]
        return v if self._k is None else v[self._k]


def _wrap(text: str, n: int) -> str:
    return "\n".join(text[i : i + n] for i in range(0, len(text), n))


def _entity_categories(arr: object, chem: _Chem) -> dict[str, dict[str, Column]]:
    info = _chain_info(arr, chem)
    starts = _atomworks_residue_starts(arr)
    chain_at = arr.get_annotation("chain_id")[starts]  # type: ignore[attr-defined]
    entity_at = arr.get_annotation("label_entity_id")[starts]  # type: ignore[attr-defined]
    entity_to_chains: dict[object, list[str]] = {}
    for cid in info:
        eid = entity_at[chain_at == cid][0]
        entity_to_chains.setdefault(eid, []).append(cid)
    ent_rows, poly_rows, seq_rows = [], [], []
    for eid in sorted(entity_to_chains):
        chains = entity_to_chains[eid]
        c = info[chains[0]]
        ent_rows.append((str(eid), c["chain_type"].entity_type(), "."))
        if not c["is_polymer"]:
            continue
        nonstd = not np.all(np.isin(c["res_name"], _STANDARD_POLYMER))
        poly_rows.append(
            (
                str(eid),
                c["chain_type"].mmcif,
                "no",
                "yes" if nonstd else "no",
                _wrap(c["noncanon"], 80),
                _wrap(c["canon"], 80),
                ",".join(str(x) for x in chains),
                "?",
            )
        )
        seq_rows += [
            (str(eid), "n", rn, rid)
            for rid, rn in zip(c["res_id"], c["res_name"], strict=True)
        ]
    out: dict[str, dict[str, Column]] = {
        "entity": {
            k: _str([r[i] for r in ent_rows])
            for i, k in enumerate(("id", "type", "pdbx_description"))
        }
    }
    if poly_rows:
        keys = (
            "entity_id",
            "type",
            "nstd_linkage",
            "nstd_monomer",
            "pdbx_seq_one_letter_code",
            "pdbx_seq_one_letter_code_can",
            "pdbx_strand_id",
            "pdbx_target_identifier",
        )
        out["entity_poly"] = {
            k: _str([r[i] for r in poly_rows]) for i, k in enumerate(keys)
        }
        out["entity_poly_seq"] = {
            "entity_id": _str([r[0] for r in seq_rows]),
            "hetero": _str([r[1] for r in seq_rows]),
            "mon_id": _str([r[2] for r in seq_rows]),
            "num": (np.asarray([r[3] for r in seq_rows], np.int64), None),
        }
    return out


def _chem_comp_type_column(arr: object, chem: _Chem) -> np.ndarray:
    """Per atom ``chem_comp_type`` (the annotation if present, else looked up per residue name)."""
    if "chem_comp_type" in arr.get_annotation_categories():  # type: ignore[attr-defined]
        return arr.get_annotation("chem_comp_type")  # type: ignore[attr-defined,no-any-return]
    starts = _biotite_residue_starts(arr)
    stops = np.append(starts[1:], len(arr.coord))  # type: ignore[attr-defined]
    names, atoms = arr.get_annotation("res_name"), arr.get_annotation("atom_name")  # type: ignore[attr-defined]
    seen: dict[str, str] = {}
    per = np.empty(len(starts), object)
    for i, (a, b) in enumerate(zip(starts.tolist(), stops.tolist(), strict=True)):
        nm = str(names[a])
        if nm not in seen:
            seen[nm] = chem.chem_type(nm, set(atoms[a:b].tolist()))
        per[i] = seen[nm]
    return np.repeat(per.astype(str), np.diff(np.append(starts, len(names))))


def _chem_comp(arr: object, chem: _Chem) -> dict[str, dict[str, Column]]:
    types = _chem_comp_type_column(arr, chem)
    starts = _atomworks_residue_starts(arr)
    names = arr.get_annotation("res_name")  # type: ignore[attr-defined]
    at = names[starts]
    uniq, first = np.unique(at, return_index=True)
    ids = uniq
    ctype = types[starts][first]
    q = np.full(len(ids), "?")
    return {
        "chem_comp": {
            "id": _str(ids),
            "name": _str(ids),
            "type": _str(ctype),
            "formula": _str(q),
            "mon_nstd_parent_comp_id": _str(q),
            "pdbx_synonyms": _str(q),
            "formula_weight": _str(q),
        }
    }


def _chem_comp_atom_bond(arr: object, chem: _Chem) -> dict[str, dict[str, Column]]:
    """``chem_comp_atom`` / ``chem_comp_bond`` rows: CCD templates; residues without one come from the array."""
    names = arr.get_annotation("res_name")  # type: ignore[attr-defined]
    codes = np.unique(names).tolist()
    atom_cols: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "comp_id",
            "atom_id",
            "type_symbol",
            "charge",
            "pdbx_aromatic_flag",
            "pdbx_leaving_atom_flag",
            "x",
            "y",
            "z",
        )
    }
    bond_cols: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "comp_id",
            "atom_id_1",
            "atom_id_2",
            "value_order",
            "pdbx_aromatic_flag",
        )
    }
    array_only: list[str] = []
    for code in codes:
        t = chem.template(code)
        if t is None:
            array_only.append(code)
            continue
        n = len(t.atom_names)
        if n:
            atom_cols["comp_id"].append(np.full(n, code))
            atom_cols["atom_id"].append(t.atom_names)
            atom_cols["type_symbol"].append(t.elements)
            atom_cols["charge"].append(t.charge.astype(np.int64))
            atom_cols["pdbx_aromatic_flag"].append(np.where(t.aromatic, "Y", "N"))
            atom_cols["pdbx_leaving_atom_flag"].append(np.where(t.leaving, "Y", "N"))
            xyz = t.coord.astype(np.float32).astype(np.float64)
            atom_cols["x"].append(xyz[:, 0])
            atom_cols["y"].append(xyz[:, 1])
            atom_cols["z"].append(xyz[:, 2])
        if len(t.bonds):
            order = np.array(
                [
                    _TYPE_TO_ORDER.get(BondType(int(b)), ("SING", "N"))
                    for b in t.bonds[:, 2]
                ],
                dtype=str,
            ).reshape(-1, 2)
            bond_cols["comp_id"].append(np.full(len(t.bonds), code))
            bond_cols["atom_id_1"].append(t.atom_names[t.bonds[:, 0]])
            bond_cols["atom_id_2"].append(t.atom_names[t.bonds[:, 1]])
            bond_cols["value_order"].append(order[:, 0])
            bond_cols["pdbx_aromatic_flag"].append(order[:, 1])
    for code in array_only:
        _array_component_atoms(arr, code, atom_cols)
    bond_rows = _array_bond_rows(arr, set(array_only))
    if bond_rows is not None:
        for k, column in bond_cols.items():
            column.append(bond_rows[k])
    out: dict[str, dict[str, Column]] = {}
    if atom_cols["comp_id"]:
        cat = lambda k: np.concatenate(atom_cols[k])
        out["chem_comp_atom"] = {
            "comp_id": _str(cat("comp_id")),
            "atom_id": _str(cat("atom_id")),
            "type_symbol": _str(cat("type_symbol")),
            "charge": (cat("charge"), None),
            "pdbx_aromatic_flag": _str(cat("pdbx_aromatic_flag")),
            "pdbx_leaving_atom_flag": _str(cat("pdbx_leaving_atom_flag")),
            "pdbx_model_Cartn_x_ideal": (cat("x"), None),
            "pdbx_model_Cartn_y_ideal": (cat("y"), None),
            "pdbx_model_Cartn_z_ideal": (cat("z"), None),
        }
    if bond_cols["comp_id"]:
        out["chem_comp_bond"] = {
            k: _str(np.concatenate(v)) for k, v in bond_cols.items()
        }
    return out


def _array_component_atoms(
    arr: object, code: str, atom_cols: dict[str, list[np.ndarray]]
) -> None:
    """chem_comp_atom rows of the first residue named ``code`` (atoms of the array itself)."""
    starts = _atomworks_residue_starts(arr)
    stops = np.append(starts[1:], len(arr.coord))  # type: ignore[attr-defined]
    names = arr.get_annotation("res_name")  # type: ignore[attr-defined]
    hit = np.flatnonzero(names[starts] == code)
    if len(hit) == 0:
        return
    a, b = int(starts[hit[0]]), int(stops[hit[0]])
    n = b - a
    cats = arr.get_annotation_categories()  # type: ignore[attr-defined]
    g = arr.get_annotation  # type: ignore[attr-defined]
    atom_cols["comp_id"].append(np.full(n, code))
    atom_cols["atom_id"].append(g("atom_name")[a:b].astype(str))
    atom_cols["type_symbol"].append(g("element")[a:b].astype(str))
    atom_cols["charge"].append(
        g("charge")[a:b].astype(np.int64) if "charge" in cats else np.zeros(n, np.int64)
    )
    atom_cols["pdbx_aromatic_flag"].append(
        np.where(g("is_aromatic")[a:b], "Y", "N")
        if "is_aromatic" in cats
        else np.full(n, "N")
    )
    atom_cols["pdbx_leaving_atom_flag"].append(
        np.where(g("is_leaving_atom")[a:b], "Y", "N")
        if "is_leaving_atom" in cats
        else np.full(n, "N")
    )
    xyz = np.asarray(arr.coord[a:b], np.float32).astype(np.float64)  # type: ignore[attr-defined]
    atom_cols["x"].append(xyz[:, 0])
    atom_cols["y"].append(xyz[:, 1])
    atom_cols["z"].append(xyz[:, 2])


def _intra_bonds(arr: object, bonds: np.ndarray) -> np.ndarray:
    """Rows of ``bonds`` whose atoms are in one residue (biotite's residue rule)."""
    if len(bonds) == 0:
        return bonds
    ridx = _residue_index(_biotite_residue_starts(arr), len(arr.coord))  # type: ignore[attr-defined]
    return bonds[ridx[bonds[:, 0]] == ridx[bonds[:, 1]]]


def _bond_value_columns(types: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(value_order, aromatic_flag, any_mask)`` of bond types (ANY bonds are blank + masked)."""
    order = np.zeros(len(types), "U4")
    arom = np.zeros(len(types), "U1")
    for i, t in enumerate(types.tolist()):
        if t == BondType.ANY:
            continue
        o, a = _TYPE_TO_ORDER[BondType(t)]
        order[i], arom[i] = o, a
    return order, arom, types == BondType.ANY


def _unique_first(*cols: np.ndarray) -> np.ndarray:
    """Sorted indices of the first row of every distinct tuple of ``cols``."""
    n = len(cols[0])
    codes = [np.unique(c, return_inverse=True)[1].astype(np.int64) for c in cols]
    order = np.lexsort(
        (np.arange(n), *reversed(codes))
    )  # first column is the primary key; ties by position
    keep = np.ones(n, bool)
    same = np.ones(max(n - 1, 0), bool)
    for c in codes:
        same &= c[order][1:] == c[order][:-1]
    keep[1:] = ~same
    return np.sort(order[keep])


def _array_bond_rows(arr: object, codes: set[str]) -> dict[str, np.ndarray] | None:
    """chem_comp_bond rows (no ordinal) from the array's own intra-residue bonds of residues in ``codes``."""
    if not codes or arr.bonds is None:  # type: ignore[attr-defined]
        return None
    sel = np.isin(arr.get_annotation("res_name"), np.asarray(sorted(codes)))  # type: ignore[attr-defined]
    sub = arr.bonds[sel]  # type: ignore[attr-defined]
    b = sub.as_array()
    if len(b) == 0:
        return None
    b[b[:, 2] == BondType.COORDINATION, 2] = BondType.SINGLE
    subview = _View(arr, np.flatnonzero(sel))
    rows = _intra_bonds(subview, b)
    if len(rows) == 0:
        return None
    nm, an = subview.get_annotation("res_name"), subview.get_annotation("atom_name")
    order, arom, _ = _bond_value_columns(rows[:, 2])
    comp, a1, a2 = nm[rows[:, 0]], an[rows[:, 0]], an[rows[:, 1]]
    # ANY bonds are '?' in the written column: blank values turn into '?'
    order = np.where(order == "", "?", order)
    arom = np.where(arom == "", "?", arom)
    keep = _unique_first(comp, a1, a2)
    return {
        "comp_id": comp[keep].astype(str),
        "atom_id_1": a1[keep].astype(str),
        "atom_id_2": a2[keep].astype(str),
        "value_order": order[keep],
        "pdbx_aromatic_flag": arom[keep],
    }


# --------------------------------------------------------------------------------------------
# preprocessing / atom_site
# --------------------------------------------------------------------------------------------
def _has_ambiguous(arr: object) -> bool:
    cats = arr.get_annotation_categories()  # type: ignore[attr-defined]
    n = len(arr.coord)  # type: ignore[attr-defined]
    codes = []
    for name in ("chain_id", "res_id", "res_name", "atom_name", "ins_code"):
        v = arr.get_annotation(name) if name in cats else np.full(n, ".")  # type: ignore[attr-defined]
        codes.append(np.unique(v, return_inverse=True)[1])
    if n < 2:
        return False
    order = np.lexsort(tuple(reversed(codes)))
    same = np.ones(n - 1, bool)
    for c in codes:
        same &= c[order][1:] == c[order][:-1]
    return bool(same.any())


def _has_multiple_altlocs(arr: object) -> bool:
    cats = arr.get_annotation_categories()  # type: ignore[attr-defined]
    if "altloc_id" not in cats:
        return False
    alt = arr.get_annotation("altloc_id")  # type: ignore[attr-defined]
    nd = np.flatnonzero(~np.isin(alt, _ALTLOC_DEFAULT_IDS))
    if len(nd) == 0:
        return False
    chains, rids, alts = arr.chain_id[nd], arr.res_id[nd], alt[nd]  # type: ignore[attr-defined]
    if "transformation_id" in cats:
        tr = arr.get_annotation("transformation_id")[nd]  # type: ignore[attr-defined]
        res_keys = set(zip(chains.tolist(), rids.tolist(), tr.tolist(), strict=True))
        alt_keys = set(
            zip(chains.tolist(), rids.tolist(), tr.tolist(), alts.tolist(), strict=True)
        )
    else:
        res_keys = set(zip(chains.tolist(), rids.tolist(), strict=True))
        alt_keys = set(zip(chains.tolist(), rids.tolist(), alts.tolist(), strict=True))
    return len(alt_keys) > len(res_keys)


def _entity_ids(arr: object) -> np.ndarray:
    """``label_entity_id`` when present, else chain entities (1-based, from residue names and links per chain)."""
    cats = arr.get_annotation_categories()  # type: ignore[attr-defined]
    if "label_entity_id" in cats:
        return arr.get_annotation("label_entity_id")  # type: ignore[attr-defined,no-any-return]
    if "chain_entity" in cats:
        return (arr.get_annotation("chain_entity") + 1).astype(np.int8)  # type: ignore[attr-defined]
    chain = arr.get_annotation("chain_id")  # type: ignore[attr-defined]
    rid, rname = arr.get_annotation("res_id"), arr.get_annotation("res_name")  # type: ignore[attr-defined]
    bonds = (
        arr.bonds.as_array() if arr.bonds is not None else np.zeros((0, 3), np.int64)
    )  # type: ignore[attr-defined]
    out = np.zeros(len(chain), np.int16)
    seen: dict[object, int] = {}
    for cid in np.unique(chain).tolist():
        idx = np.flatnonzero(chain == cid)
        ur, first = np.unique(rid[idx], return_index=True)
        node = {int(r): k for k, r in enumerate(ur.tolist())}
        in_chain = np.isin(bonds[:, 0], idx) & np.isin(bonds[:, 1], idx)
        edges = set()
        for a, b in bonds[in_chain, :2].tolist():
            x, y = node[int(rid[a])], node[int(rid[b])]
            if x != y:
                edges.add((min(x, y), max(x, y)))
        key = (tuple(rname[idx][first].tolist()), tuple(sorted(edges)))
        out[idx] = seen.setdefault(key, len(seen))
    return (out + 1).astype(np.int8)


def _cell(box: np.ndarray) -> dict[str, Column]:
    box = np.asarray(box)
    if box.ndim == 3:
        box = box[0]
    a, b, c = box[0], box[1], box[2]
    la, lb, lc = np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c)
    alpha = np.arccos(np.dot(b, c) / (lb * lc))
    beta = np.arccos(np.dot(a, c) / (la * lc))
    gamma = np.arccos(np.dot(a, b) / (la * lb))
    vals = {
        "length_a": la,
        "length_b": lb,
        "length_c": lc,
        "angle_alpha": np.rad2deg(alpha),
        "angle_beta": np.rad2deg(beta),
        "angle_gamma": np.rad2deg(gamma),
    }
    return {k: (np.asarray([v]), None) for k, v in vals.items()}


def _struct_conn(arr: object, atom_site: dict[str, Column]) -> dict[str, Column] | None:
    bonds = arr.bonds  # type: ignore[attr-defined]
    b = bonds.as_array()
    if len(b) == 0:
        return None
    ridx = _residue_index(_biotite_residue_starts(arr), len(arr.coord))  # type: ignore[attr-defined]
    b = b[ridx[b[:, 0]] != ridx[b[:, 1]]]
    if len(b) == 0:
        return None
    rn, an = arr.get_annotation("res_name"), arr.get_annotation("atom_name")  # type: ignore[attr-defined]
    canonical = (
        np.isin(rn[b[:, 0]], _CANONICAL_LINK_RESIDUES)
        & np.isin(rn[b[:, 1]], _CANONICAL_LINK_RESIDUES)
        & np.isin(an[b[:, 0]], ("C", "O3'"))
        & np.isin(an[b[:, 1]], ("N", "P"))
        & (ridx[b[:, 1]] - ridx[b[:, 0]] == 1)
    )
    b = b[~canonical]
    if len(b) == 0:
        return None
    types = b[:, 2]
    conn_type = np.where(types == BondType.COORDINATION, "metalc", "covale")
    order = np.array([_STRUCT_CONN_ORDER[BondType(int(t))] for t in types], dtype=str)
    mask = np.where(np.isin(types, (BondType.ANY, BondType.COORDINATION)), 2, 0).astype(
        np.uint8
    )
    out: dict[str, Column] = {
        "id": (np.arange(1, len(b) + 1, dtype=np.int64), None),
        "conn_type_id": _str(conn_type),
        "pdbx_value_order": (order, mask),
    }
    for col in (
        "label_asym_id",
        "label_comp_id",
        "label_seq_id",
        "label_atom_id",
        "pdbx_PDB_ins_code",
    ):
        for i in range(2):
            vals, mk = atom_site[col]
            name = _conn_name(col, i + 1)
            out[name] = (vals[b[:, i]], None if mk is None else mk[b[:, i]])
    return out


def _conn_name(col: str, partner: int) -> str:
    if col.startswith("pdbx_"):
        return f"pdbx_ptnr{partner}_{col[len('pdbx_') :]}"
    return f"ptnr{partner}_{col}"


def _row_mask(mask: np.ndarray | None, idx: np.ndarray) -> np.ndarray | None:
    return None if mask is None else mask[idx]


@dataclass
class _Prepared:
    arr: AtomArray
    sa: list[StandardAnnotationValue]
    extra_fields: list[str]


def _prepare(
    arr: AtomArray,
    sa: list[StandardAnnotationValue],
    *,
    extra_fields: Sequence[str] | str,
    chain_disambiguation: str | None,
    save_sa: bool,
    include_nan: bool,
) -> _Prepared:
    arr = arr.copy()
    arr.coord = np.round(arr.coord, 3)
    cats = arr.get_annotation_categories()
    fields = extra_fields
    if _has_ambiguous(arr):
        if chain_disambiguation is None:
            message = (
                "Ambiguous chain annotations detected. Multiple atoms share the same "
                "(chain_id, res_id, res_name, atom_name, ins_code) identifier."
            )
            raise ValueError(message)
        if chain_disambiguation == "transformation_id":
            if "transformation_id" not in cats:
                message = "chain_disambiguation='transformation_id' specified, but structure lacks 'transformation_id'."
                raise ValueError(message)
            if isinstance(fields, list | tuple) and "transformation_id" not in fields:
                fields = [*fields, "transformation_id"]
        elif chain_disambiguation == "chain_iid":
            if "chain_iid" not in cats:
                message = "chain_disambiguation='chain_iid' specified, but structure lacks 'chain_iid'."
                raise ValueError(message)
            arr.set_annotation("chain_id", arr.get_annotation("chain_iid"))
    # numeric element symbols -> symbols
    el = arr.get_annotation("element")
    uniq = np.unique(el)
    if any(x in _NUMBER_TO_ELEMENT for x in uniq.tolist()):
        table = {x: _NUMBER_TO_ELEMENT.get(x, x) for x in uniq.tolist()}
        arr.set_annotation("element", np.array([table[x] for x in el.tolist()]))
    if "altloc_id" in cats and str(arr.get_annotation("altloc_id")[0]).strip() == "":
        arr.set_annotation("altloc_id", np.full(len(arr), ".", "U1"))
    if isinstance(fields, str):
        legacy = set()
        names = sorted(
            set(arr.get_annotation_categories()) - _STANDARD_CIF_ANNOTATIONS - legacy
        )
        # The standard-annotation names stay in `names` even when `save_sa` writes them as
        # annotations: upstream's own output lists them in both places, and the equality
        # tests against it compare the columns. (This was `[x for x in names if x not in
        # sa_names or True]`, a filter the `or True` had always disabled.)
        fields = names
    fields = list(fields)
    scalar = (
        [s.full_name for s in sa if s.n_body == 1 and np.asarray(s.value).ndim == 1]
        if save_sa
        else []
    )
    if save_sa and not isinstance(extra_fields, str):
        existing = set(fields)
        fields += [f for f in scalar if f not in existing]
    if not include_nan:
        keep = ~np.isnan(arr.coord).any(axis=1)
        if not keep.all():
            idx = np.flatnonzero(keep)
            remap = np.full(len(arr), -1, np.int64)
            remap[idx] = np.arange(len(idx))
            arr = arr[keep]
            new_sa = []
            for s in sa:
                v = s.value
                if s.n_body == 2:
                    pairs, vals = v  # type: ignore[misc]
                    ok = keep[pairs[:, 0]] & keep[pairs[:, 1]]
                    v = (remap[pairs[ok]], np.asarray(vals)[ok])
                elif s.n_body == 1:
                    v = np.asarray(v)[keep]
                new_sa.append(StandardAnnotationValue(s.full_name, s.n_body, v))
            sa = new_sa
    if "label_entity_id" not in arr.get_annotation_categories():
        arr.set_annotation("label_entity_id", _entity_ids(arr))
    if arr.bonds is not None:
        b = arr.bonds.as_array()
        coord = b[:, 2] == BondType.COORDINATION
        if coord.any():
            ridx = _residue_index(_atomworks_residue_starts(arr), len(arr))
            remap_mask = coord & (ridx[b[:, 0]] == ridx[b[:, 1]])
            if remap_mask.any():
                b[remap_mask, 2] = BondType.SINGLE
                arr.bonds = BondList(len(arr), b)
    arr.set_annotation("atom_array_index", np.arange(len(arr)))
    if "atom_array_index" not in fields:
        fields.append("atom_array_index")
    return _Prepared(arr, sa, fields)


def _atom_site(prep: _Prepared) -> dict[str, Column]:
    arr = prep.arr
    n = len(arr)
    g = arr.get_annotation
    cats = arr.get_annotation_categories()
    s: dict[str, Column] = {}
    s["group_PDB"] = _str(np.where(g("hetero"), "HETATM", "ATOM"))
    s["type_symbol"] = (g("element"), None)
    s["label_atom_id"] = (g("atom_name"), None)
    s["label_alt_id"] = (np.full(n, "."), np.ones(n, np.uint8))
    s["label_comp_id"] = (g("res_name"), None)
    s["label_asym_id"] = (g("chain_id"), None)
    s["label_entity_id"] = (g("label_entity_id"), None)
    s["label_seq_id"] = (g("res_id"), None)
    ins = g("ins_code")
    s["pdbx_PDB_ins_code"] = (ins, np.where(ins == "", 1, 0).astype(np.uint8))
    s["auth_seq_id"] = s["label_seq_id"]
    s["auth_comp_id"] = s["label_comp_id"]
    s["auth_asym_id"] = s["label_asym_id"]
    s["auth_atom_id"] = s["label_atom_id"]
    if "atom_id" in cats:
        s["id"] = (g("atom_id"), None)
    if "b_factor" in cats:
        s["B_iso_or_equiv"] = (g("b_factor"), None)
    if "occupancy" in cats:
        s["occupancy"] = (g("occupancy"), None)
    if "charge" in cats:
        ch = g("charge")
        s["pdbx_formal_charge"] = (np.where(ch == 0, "?", np.char.mod("%+d", ch)), None)
    reserved = [*s.keys(), *_RESERVED_EXTRA]
    sa_values = {x.full_name: x.value for x in prep.sa}
    for name in prep.extra_fields:
        if name in reserved:
            message = f"Annotation name '{name}' is reserved and cannot be written to as extra field."
            raise ValueError(message)
        s[name] = (np.asarray(sa_values[name] if name in sa_values else g(name)), None)
    xyz = arr.coord
    s["Cartn_x"], s["Cartn_y"], s["Cartn_z"] = (
        (xyz[:, 0], None),
        (xyz[:, 1], None),
        (xyz[:, 2], None),
    )
    s["pdbx_PDB_model_num"] = (np.ones(n, np.int32), None)
    if "atom_id" not in cats:
        s["id"] = (np.arange(1, n + 1, dtype=np.int64), None)
    if "label_alt_id" in cats and _has_multiple_altlocs(arr):
        s["label_alt_id"] = (g("label_alt_id"), None)
    return s


def _sa_categories(prep: _Prepared) -> dict[str, dict[str, Column]]:
    out: dict[str, dict[str, Column]] = {}
    n = len(prep.arr)
    for s in prep.sa:
        if s.n_body == 1 and np.asarray(s.value).ndim == 1:
            continue
        if s.n_body == 2:
            pairs, values = s.value  # type: ignore[misc]
            if len(pairs) > 10_000:
                message = f"StandardAnnotation '{s.full_name}' would write {len(pairs)} rows, exceeding the limit of 10000."
                raise ValueError(message)
            idxs = np.asarray(pairs)
        elif np.asarray(s.value).ndim == 0:
            idxs, values = np.empty((1, 0), int), s.value
        else:
            idxs, values = np.arange(n), s.value
        idxs = _atleast_2d_last(idxs)
        values = _atleast_2d_last(values)
        cols: dict[str, Column] = {
            f"idx{i}": (idxs[:, i], None) for i in range(idxs.shape[1])
        }
        cols |= {f"val{i}": (values[:, i], None) for i in range(values.shape[1])}
        cols = {k: v for k, v in cols.items() if len(v[0])}
        if cols:
            out[s.full_name] = cols
    return out


def _atleast_2d_last(a: object) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 0:
        return a.reshape(1, 1)
    if a.ndim == 1:
        return a[:, None]
    return a


def _extra_category_columns(spec: dict) -> dict[str, Column]:
    cols: dict[str, Column] = {}
    for k, v in spec.items():
        a = np.atleast_1d(np.asarray(v))
        if len(a) == 0:
            continue
        cols[k] = (a, None)
    return cols


# --------------------------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------------------------
def _login() -> str:
    try:
        return os.getlogin()
    except OSError:
        return "unknown_user"


def to_cif_text(
    structure: AtomArray,
    *,
    id: str = "unknown_id",  # noqa: A002
    author: str | None = None,
    date: str | None = None,
    time: str | None = None,
    include_entity_categories: bool = False,
    include_chem_comp: bool = True,
    include_nan_coords: bool = True,
    extra_fields: Sequence[str] | str = (),
    extra_categories: dict | None = None,
    chain_disambiguation: str | None = None,
    save_standard_annotations: bool = True,
    standard_annotations: Sequence[StandardAnnotationValue] | None = None,
    ccd: CcdSource | None = None,
    ccd_entries: dict[str, CcdTemplate] | None = None,
) -> bytes:
    """The bytes ``to_cif_file`` writes (``include_entity_categories`` defaults to False here, as
    atomworks' ``CIFWriteConfig``; ``to_cif_file`` below defaults it to True as atomworks' file writer).
    """
    if ccd is None:
        ccd = _default_ccd()
    if standard_annotations is None:
        getter = getattr(structure, "standard_annotations", None)
        standard_annotations = list(getter()) if callable(getter) else []
    sa = list(standard_annotations)
    # fixed, not the wall clock: the same seed must give the same bytes (``date`` / ``time`` still override)
    date = date or ENTRY_DATE
    time = time or ENTRY_TIME
    author = _login() if author is None else author
    chem = _Chem(ccd, ccd_entries)
    base = structure
    if "label_entity_id" not in structure.get_annotation_categories():
        base = structure.copy()
        base.set_annotation("label_entity_id", _entity_ids(structure))
    prep = _prepare(
        base,
        sa,
        extra_fields=extra_fields or [],
        chain_disambiguation=chain_disambiguation,
        save_sa=save_standard_annotations,
        include_nan=include_nan_coords,
    )
    parts: list[bytes] = [f"data_{id}\n#\n".encode()]
    ent_src = base
    entry = {"id": id, "author": author, "date": date, "time": time}
    parts.append(
        _category("entry", {k: _str([v]) for k, v in entry.items() if v != ""})
    )
    if include_entity_categories:
        try:
            for name, cols in _entity_categories(ent_src, chem).items():
                parts.append(_category(name, cols))
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to build `_build_entity_categories`: %s", e)
    if include_chem_comp:
        try:
            for name, cols in _chem_comp(ent_src, chem).items():
                parts.append(_category(name, cols))
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to build `_build_chem_comp`: %s", e)
    atom_site = _atom_site(prep)
    arr = prep.arr
    conn = _struct_conn(arr, atom_site) if arr.bonds is not None else None
    # biotite's own chem_comp_bond (kept when atomworks' replacement is empty; else replaced in place)
    biotite_bond = None
    if arr.bonds is not None:
        b = _intra_bonds(arr, arr.bonds.as_array())
        if len(b):
            order, arom, anym = _bond_value_columns(b[:, 2])
            nm, an = arr.get_annotation("res_name"), arr.get_annotation("atom_name")
            keep = _unique_first(nm[b[:, 0]], an[b[:, 0]], an[b[:, 1]])
            m = np.where(anym[keep], 2, 0).astype(np.uint8)
            biotite_bond = {
                "pdbx_ordinal": (np.arange(1, len(keep) + 1, dtype=np.int32), None),
                "comp_id": (nm[b[keep, 0]], None),
                "atom_id_1": (an[b[keep, 0]], None),
                "atom_id_2": (an[b[keep, 1]], None),
                "value_order": (order[keep], m),
                "pdbx_aromatic_flag": (arom[keep], m),
                "pdbx_stereo_config": (
                    np.zeros(len(keep), "U1"),
                    np.full(len(keep), 2, np.uint8),
                ),
            }
    comp_atom_bond: dict[str, dict[str, Column]] = {}
    if include_chem_comp:
        try:
            comp_atom_bond = _chem_comp_atom_bond(base, chem)
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to build _build_chem_comp_atom: %s", e)
    if conn is not None:
        parts.append(_category("struct_conn", conn))
    bond_cols = comp_atom_bond.get("chem_comp_bond", biotite_bond)
    if (
        bond_cols is not None and biotite_bond is not None
    ):  # biotite's category exists: replaced in place
        parts.append(_category("chem_comp_bond", bond_cols))
    parts.append(_category("atom_site", atom_site))
    if arr.box is not None:
        parts.append(_category("cell", _cell(arr.box)))
    cats: dict[str, dict[str, Column]] = {}
    if save_standard_annotations:
        cats.update(_sa_categories(prep))
    for name, spec in (extra_categories or {}).items():
        cols = _extra_category_columns(spec)
        if cols:
            cats[name] = cols
    for name, cols in cats.items():
        parts.append(_category(name, cols))
    if "chem_comp_atom" in comp_atom_bond:
        parts.append(_category("chem_comp_atom", comp_atom_bond["chem_comp_atom"]))
    if (
        bond_cols is not None and biotite_bond is None
    ):  # new category: appended after chem_comp_atom
        parts.append(_category("chem_comp_bond", bond_cols))
    return b"".join(parts)


_DEFAULT_CCD: CcdSource | None = None


def _default_ccd() -> CcdSource:
    global _DEFAULT_CCD  # noqa: PLW0603
    if _DEFAULT_CCD is None:
        from foldjet.data.structure.aw_ccd import default_components_path

        path = get_config().paths.ccd_cif or default_components_path()
        if not path:
            message = "no component dictionary: pass ccd=... or set paths.ccd_cif in foldjet config"
            raise RuntimeError(message)
        _DEFAULT_CCD = NativeCcd(path)
    return _DEFAULT_CCD


def to_cif_file(
    structure: AtomArray,
    path: str | os.PathLike,
    *,
    id: str | None = None,  # noqa: A002
    include_entity_categories: bool = True,
    **kwargs: object,
) -> Path:
    """Write :func:`to_cif_text` to ``path`` (the entry id defaults to the file name)."""
    path = Path(os.path.abspath(path))
    data = to_cif_text(
        structure,
        id=id or path.name,
        include_entity_categories=include_entity_categories,
        **kwargs,
    )  # type: ignore[arg-type]
    path.write_bytes(data)
    return path


# --------------------------------------------------------------------------------------------
# PXDesign: ``pxdesign.data.utils.CIFWriter.save_to_cif`` (biotite 1.0.1 ``set_structure`` semantics)
# --------------------------------------------------------------------------------------------
_PX_STD_RESIDUES = frozenset(
    (
        *_STANDARD_AA,
        "UNK",
        "A",
        "G",
        "C",
        "U",
        "N",
        "DA",
        "DG",
        "DC",
        "DT",
        "DN",
        "xpb",
        "xpa",
        "rbb",
        "raa",
    )
)
_PX_CHEM_COMP_FIELDS = (
    "id",
    "type",
    "mon_nstd_flag",
    "name",
    "pdbx_synonyms",
    "formula",
    "formula_weight",
)


def _legacy_residue_starts(arr: object) -> np.ndarray:
    """Biotite 1.0.1: a new residue where chain_id, res_id, ins_code or res_name changes."""
    return _residue_starts(arr, extra=("res_name",))


def _px_chem_comp(arr: object, ccd: NativeCcd) -> dict[str, Column]:
    cols: dict[str, list[str]] = {}
    for code in np.unique(arr.get_annotation("res_name")).tolist():  # type: ignore[attr-defined]
        row = ccd.chem_comp_row(code)
        if row is None:
            vals = {
                "id": code,
                "type": "?",
                "name": "?",
                "mon_nstd_flag": "n",
                "pdbx_synonyms": "?",
                "formula": "?",
                "formula_weight": "?",
            }
        else:
            if code in _PX_STD_RESIDUES and code not in ("N", "DN", "UNK"):
                flag = "y"
            elif row["type"] == "non-polymer":
                flag = "."
            else:
                flag = "n"
            vals = {**row, "mon_nstd_flag": flag}
        for k, v in vals.items():
            cols.setdefault(k, []).append(v)
    return {k: _str(v) for k, v in cols.items()}


def px_cif_text(
    atom_array: AtomArray,
    entity_poly_type: dict | None,
    *,
    entry_id: str,
    block_name: str | None = None,
    include_bonds: bool = False,
    atom_array_output_mask: np.ndarray | None = None,
    ccd: NativeCcd | None = None,
) -> bytes:
    """The bytes of ``CIFWriter(atom_array, entity_poly_type, mask).save_to_cif(path, entry_id, include_bonds)``.

    ``block_name`` is the output file name without ``.cif`` (the data block name); the PXDesign arrays are
    protenix arrays: ``label_entity_id`` / ``label_asym_id`` / ``is_resolved`` annotations.
    """
    if ccd is None:
        ccd = _default_ccd()  # type: ignore[assignment]
    g = atom_array.get_annotation
    cats = atom_array.get_annotation_categories()
    parts: list[bytes] = [
        f"data_{block_name if block_name is not None else entry_id}\n#\n".encode()
    ]
    parts.append(_category("entry", {"id": _str([entry_id])}))
    parts.append(_category("chem_comp", _px_chem_comp(atom_array, ccd)))
    if entity_poly_type:
        eids = np.sort(np.unique(g("label_entity_id")))
        ent = {"id": [], "pdbx_description": [], "type": []}
        for e in eids.tolist():
            ent["id"].append(str(e))
            ent["pdbx_description"].append(".")
            ent["type"].append("polymer" if e in entity_poly_type else "non-polymer")
        parts.append(_category("entity", {k: _str(v) for k, v in ent.items()}))
        poly: dict[str, list] = {"entity_id": [], "pdbx_strand_id": [], "type": []}
        asym, ent_col = g("label_asym_id"), g("label_entity_id")
        for e, t in entity_poly_type.items():
            ids = np.unique(asym[ent_col == e])
            s = ",".join(ids.tolist())
            if s == "":
                continue
            poly["entity_id"].append(str(e))
            poly["pdbx_strand_id"].append(s)
            poly["type"].append(str(t))
        if poly["entity_id"]:
            parts.append(
                _category("entity_poly", {k: _str(v) for k, v in poly.items()})
            )
            seq: dict[str, list] = {
                "entity_id": [],
                "hetero": [],
                "mon_id": [],
                "num": [],
            }
            for _e, s in zip(poly["entity_id"], poly["pdbx_strand_id"], strict=True):
                first = s.split(",")[0]
                sel = np.flatnonzero(asym == first)
                chain = g("chain_id")[sel]
                rid = g("res_id")[sel]
                brk = np.flatnonzero((np.diff(rid) < 0) | (chain[1:] != chain[:-1])) + 1
                end = int(brk[0]) if len(brk) else len(sel)
                sub = sel[:end]
                starts = _legacy_residue_starts(_View(atom_array, sub))
                pick = sub[starts]
                seq["entity_id"] += [
                    str(x) for x in g("label_entity_id")[pick].tolist()
                ]
                seq["hetero"] += ["y" if h else "n" for h in g("hetero")[pick].tolist()]
                seq["mon_id"] += g("res_name")[pick].tolist()
                seq["num"] += g("res_id")[pick].tolist()
            parts.append(
                _category(
                    "entity_poly_seq",
                    {
                        "entity_id": _str(seq["entity_id"]),
                        "hetero": _str(seq["hetero"]),
                        "mon_id": _str(seq["mon_id"]),
                        "num": (np.asarray(seq["num"], np.int64), None),
                    },
                )
            )
    if atom_array_output_mask is not None:
        starts = _legacy_residue_starts(atom_array)
        stops = np.append(starts[1:], len(atom_array))
        resolved = g("is_resolved")
        is_start = np.zeros(len(atom_array_output_mask), bool)
        for a, b in zip(starts.tolist(), stops.tolist(), strict=True):
            if not resolved[a:b].any():
                is_start[a] = True
        mask = (~atom_array_output_mask) & is_start
        if mask.any():
            polymer = np.isin(g("label_entity_id")[mask], list(entity_poly_type.keys()))
            k = int(mask.sum())
            parts.append(
                _category(
                    "pdbx_unobs_or_zero_occ_residues",
                    {
                        "id": (np.arange(k) + 1, None),
                        "PDB_model_num": (np.ones(k, np.int64), None),
                        "polymer_flag": _str(np.where(polymer, "Y", "N")),
                        "occupancy_flag": (np.ones(k, np.int64), None),
                        "auth_asym_id": (g("chain_id")[mask], None),
                        "auth_comp_id": (g("res_name")[mask], None),
                        "auth_seq_id": (g("res_id")[mask], None),
                        "PDB_ins_code": _str(["?"] * k),
                        "label_asym_id": (g("chain_id")[mask], None),
                        "label_comp_id": (g("res_name")[mask], None),
                        "label_seq_id": (g("res_id")[mask], None),
                    },
                )
            )
        arr = atom_array[atom_array_output_mask]
    else:
        arr = atom_array
    n = len(arr)
    g = arr.get_annotation
    cats = arr.get_annotation_categories()
    s: dict[str, Column] = {}
    s["group_PDB"] = _str(np.where(g("hetero"), "HETATM", "ATOM"))
    s["type_symbol"] = (g("element"), None)
    s["label_atom_id"] = (g("atom_name"), None)
    s["label_alt_id"] = (np.full(n, "."), np.ones(n, np.uint8))
    s["label_comp_id"] = (g("res_name"), None)
    s["label_asym_id"] = (g("chain_id"), None)
    chain = g("chain_id")
    firsts = {c: i + 1 for i, c in enumerate(dict.fromkeys(chain.tolist()))}
    s["label_entity_id"] = (
        np.array([firsts[c] for c in chain.tolist()], np.int64),
        None,
    )
    s["label_seq_id"] = (g("res_id"), None)
    ins = g("ins_code")
    s["pdbx_PDB_ins_code"] = (ins, np.where(ins == "", 1, 0).astype(np.uint8))
    s["auth_seq_id"], s["auth_comp_id"] = s["label_seq_id"], s["label_comp_id"]
    s["auth_asym_id"], s["auth_atom_id"] = s["label_asym_id"], s["label_atom_id"]
    if "atom_id" in cats:
        s["id"] = (g("atom_id"), None)
    if "b_factor" in cats:
        s["B_iso_or_equiv"] = (g("b_factor"), None)
    if "occupancy" in cats:
        s["occupancy"] = (g("occupancy"), None)
    if "charge" in cats:
        ch = g("charge")
        s["pdbx_formal_charge"] = (np.where(ch == 0, "?", np.char.mod("%+d", ch)), None)
    conn = bond = None
    if arr.bonds is not None:
        b = arr.bonds.as_array()
        if len(b):
            ridx = _residue_index(_legacy_residue_starts(arr), n)
            inter = b[ridx[b[:, 0]] != ridx[b[:, 1]]]
            if len(inter):
                rn, an = g("res_name"), g("atom_name")
                canonical = (
                    np.isin(rn[inter[:, 0]], _CANONICAL_LINK_RESIDUES)
                    & np.isin(rn[inter[:, 1]], _CANONICAL_LINK_RESIDUES)
                    & np.isin(an[inter[:, 0]], ("C", "O3'"))
                    & np.isin(an[inter[:, 1]], ("N", "P"))
                    & (ridx[inter[:, 1]] - ridx[inter[:, 0]] == 1)
                )
                inter = inter[~canonical]
            if len(inter):
                types = inter[:, 2]
                order = np.array(
                    [_STRUCT_CONN_ORDER[BondType(int(t))] for t in types], dtype=str
                )
                conn = {
                    "id": (np.arange(1, len(inter) + 1, dtype=np.int64), None),
                    "conn_type_id": _str(np.full(len(inter), "covale")),
                    "pdbx_value_order": (
                        order,
                        np.where(types == BondType.ANY, 2, 0).astype(np.uint8),
                    ),
                }
                for col in (
                    "label_asym_id",
                    "label_comp_id",
                    "label_seq_id",
                    "label_atom_id",
                    "pdbx_PDB_ins_code",
                ):
                    vals, mk = s[col]
                    for i in range(2):
                        conn[_conn_name(col, i + 1)] = (
                            vals[inter[:, i]],
                            None if mk is None else mk[inter[:, i]],
                        )
            if include_bonds:
                intra = b[ridx[b[:, 0]] == ridx[b[:, 1]]]
                if len(intra):
                    order, arom, anym = _bond_value_columns(intra[:, 2])
                    rn, an = g("res_name"), g("atom_name")
                    keep = _unique_first(
                        rn[intra[:, 0]], an[intra[:, 0]], an[intra[:, 1]]
                    )
                    m = np.where(anym[keep], 2, 0).astype(np.uint8)
                    bond = {
                        "pdbx_ordinal": (
                            np.arange(1, len(keep) + 1, dtype=np.int32),
                            None,
                        ),
                        "comp_id": (rn[intra[keep, 0]], None),
                        "atom_id_1": (an[intra[keep, 0]], None),
                        "atom_id_2": (an[intra[keep, 1]], None),
                        "value_order": (order[keep], m),
                        "pdbx_aromatic_flag": (arom[keep], m),
                        "pdbx_stereo_config": (
                            np.zeros(len(keep), "U1"),
                            np.full(len(keep), 2, np.uint8),
                        ),
                    }
    xyz = arr.coord
    s["Cartn_x"], s["Cartn_y"], s["Cartn_z"] = (
        (xyz[:, 0], None),
        (xyz[:, 1], None),
        (xyz[:, 2], None),
    )
    s["pdbx_PDB_model_num"] = (np.ones(n, np.int32), None)
    if "atom_id" not in cats:
        s["id"] = (np.arange(1, n + 1, dtype=np.int64), None)
    if "occupancy" not in s:
        s["occupancy"] = (np.ones(n, np.float64), None)
    if "label_entity_id" in cats:
        s["label_entity_id"] = (g("label_entity_id"), None)
    if conn is not None:
        parts.append(_category("struct_conn", conn))
    if bond is not None:
        parts.append(_category("chem_comp_bond", bond))
    parts.append(_category("atom_site", s))
    if arr.box is not None:
        parts.append(_category("cell", _cell(arr.box)))
    return b"".join(parts)
