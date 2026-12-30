"""mmCIF text in the shape RFD4's exports have (``atomworks``' ``to_cif_file`` without entity
categories): ``_entry``, ``_chem_comp``, ``_struct_conn``, ``_chem_comp_bond``, ``atom_site``
and ``_chem_comp_atom``, the component categories read from the CCD by code.

The per-code category text is built once and kept, so a design's file is the concatenation of
cached text and one native pass over its ``atom_site`` rows.
"""

from __future__ import annotations

import functools
import getpass
from pathlib import Path

import numpy as np

from foldjet.data.structure.ccd import CcdIndex
from foldjet.data.structure.cif_out import ENTRY_DATE, ENTRY_TIME
from foldjet.data.structure.io import _rows, cif_token
from foldjet.data.structure.table import AtomTable

__all__ = ["CcdTexts", "cif_text", "write_cif_file"]

_CANONICAL = np.array(
    [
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
        "PYL",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "SEC",
        "A",
        "DA",
        "G",
        "DG",
        "C",
        "DC",
        "U",
        "DT",
    ]
)
_ORDER_NAME = {
    1: "sing",
    2: "doub",
    3: "trip",
    4: "quad",
    5: "sing",
    6: "doub",
    7: "trip",
}


class CcdTexts:
    """Preformatted ``chem_comp`` / ``chem_comp_atom`` / ``chem_comp_bond`` rows per code."""

    def __init__(self, ccd: CcdIndex) -> None:
        self._ccd = ccd
        self._cache: dict[str, tuple[str, str, str]] = {}

    def __call__(self, code: str) -> tuple[str, str, str]:
        if code in self._cache:
            return self._cache[code]
        ccd = self._ccd
        if code in ccd:
            block = ccd.block(code)
            ctype = (
                cif_token(block.text("chem_comp", "type"))
                if block.has("chem_comp", "type")
                else "?"
            )
            comp = f"{cif_token(code)} {cif_token(code)} {ctype} ? ? ? ?\n"
            atoms = bonds = ""
            if "chem_comp_atom" in block:
                c = "chem_comp_atom"
                atom_id = block.strings(c, "atom_id").tolist()
                elem = block.strings(c, "type_symbol").tolist()
                charge = block.strings(c, "charge").tolist()
                arom = block.strings(c, "pdbx_aromatic_flag").tolist()
                leave = block.strings(c, "pdbx_leaving_atom_flag").tolist()
                xyz = [
                    block.strings(c, f"pdbx_model_Cartn_{d}_ideal").tolist()
                    for d in "xyz"
                ]
                atoms = "".join(
                    f"{cif_token(code)} {cif_token(a)} {cif_token(e)} {ch} {ar} {lv} {x} {y} {z}\n"
                    for a, e, ch, ar, lv, x, y, z in zip(
                        atom_id, elem, charge, arom, leave, *xyz, strict=True
                    )
                )
            if "chem_comp_bond" in block:
                c = "chem_comp_bond"
                cols = [
                    block.strings(c, k).tolist()
                    for k in (
                        "atom_id_1",
                        "atom_id_2",
                        "value_order",
                        "pdbx_aromatic_flag",
                    )
                ]
                bonds = "".join(
                    f"{cif_token(code)} {cif_token(a)} {cif_token(b)} {o} {f}\n"
                    for a, b, o, f in zip(*cols, strict=True)
                )
        else:
            comp, atoms, bonds = (
                f"{cif_token(code)} {cif_token(code)} ? ? ? ? ?\n",
                "",
                "",
            )
        self._cache[code] = (comp, atoms, bonds)
        return self._cache[code]


_COMP_HEAD = "loop_\n" + "".join(
    f"_chem_comp.{k}\n"
    for k in (
        "id",
        "name",
        "type",
        "formula",
        "mon_nstd_parent_comp_id",
        "pdbx_synonyms",
        "formula_weight",
    )
)
_BOND_HEAD = "loop_\n" + "".join(
    f"_chem_comp_bond.{k}\n"
    for k in ("comp_id", "atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag")
)
_ATOM_HEAD = "loop_\n" + "".join(
    f"_chem_comp_atom.{k}\n"
    for k in (
        "comp_id",
        "atom_id",
        "type_symbol",
        "charge",
        "pdbx_aromatic_flag",
        "pdbx_leaving_atom_flag",
        "pdbx_model_Cartn_x_ideal",
        "pdbx_model_Cartn_y_ideal",
        "pdbx_model_Cartn_z_ideal",
    )
)
_CONN_ITEMS = (
    "id",
    "conn_type_id",
    "pdbx_value_order",
    "ptnr1_label_asym_id",
    "ptnr2_label_asym_id",
    "ptnr1_label_comp_id",
    "ptnr2_label_comp_id",
    "ptnr1_label_seq_id",
    "ptnr2_label_seq_id",
    "ptnr1_label_atom_id",
    "ptnr2_label_atom_id",
    "pdbx_ptnr1_PDB_ins_code",
    "pdbx_ptnr2_PDB_ins_code",
    "ptnr1_transformation_id",
    "ptnr2_transformation_id",
)


def _struct_conn(table: AtomTable) -> str:
    bonds = table.bonds
    if bonds is None or len(bonds) == 0:
        return ""
    a, b = bonds[:, 0], bonds[:, 1]
    starts = table.residue_starts()
    residue = np.zeros(len(table), np.int64)
    residue[starts] = 1
    residue = np.cumsum(residue)
    inter = residue[a] != residue[b]
    a, b, kind = a[inter], b[inter], bonds[inter, 2]
    # the "standard" links biotite leaves out: backbone bonds between adjacent canonical residues
    canonical = (
        np.isin(table.res_name[a], _CANONICAL)
        & np.isin(table.res_name[b], _CANONICAL)
        & np.isin(table.atom_name[a], ("C", "O3'"))
        & np.isin(table.atom_name[b], ("N", "P"))
        & (residue[b] - residue[a] == 1)
    )
    a, b, kind = a[~canonical], b[~canonical], kind[~canonical]
    if len(a) == 0:
        return ""
    order = np.lexsort((b, a))
    a, b, kind = a[order], b[order], kind[order]
    trans = table.extra.get("transformation_id")
    rows = []
    for n, (i, j, t) in enumerate(
        zip(a.tolist(), b.tolist(), kind.tolist(), strict=True), start=1
    ):
        ti = int(trans[i]) if trans is not None else 1
        tj = int(trans[j]) if trans is not None else 1
        rows.append(
            f"{n} covale {_ORDER_NAME.get(t, 'sing')} {cif_token(str(table.chain_id[i]))} {cif_token(str(table.chain_id[j]))} "
            f"{cif_token(str(table.res_name[i]))} {cif_token(str(table.res_name[j]))} {table.res_id[i]} {table.res_id[j]} "
            f"{cif_token(str(table.atom_name[i]))} {cif_token(str(table.atom_name[j]))} "
            f"{cif_token(str(table.ins_code[i]) or '.')} {cif_token(str(table.ins_code[j]) or '.')} {ti} {tj}\n"
        )
    return (
        "loop_\n"
        + "".join(f"_struct_conn.{k}\n" for k in _CONN_ITEMS)
        + "".join(rows)
        + "#\n"
    )


def cif_text(
    table: AtomTable, texts: CcdTexts, *, entry_id: str, author: str | None = None
) -> bytes:
    """The file's bytes.  ``table.extra`` may hold ``label_entity_id``, ``label_alt_id``, ``auth_seq_id``,
    ``atom_id``, ``charge`` and ``transformation_id``; a missing one gets atomworks' default.
    """
    n = len(table)
    if author is None:
        author = _user()
    head = (
        f"data_{entry_id}\n#\n_entry.id {entry_id}\n_entry.author {author}\n_entry.date {ENTRY_DATE}\n"
        f"_entry.time {ENTRY_TIME}\n#\n"
    )
    codes = sorted(set(table.res_name.tolist()))
    parts = [
        head,
        _COMP_HEAD,
        "".join(texts(c)[0] for c in codes),
        "#\n",
        _struct_conn(table),
    ]
    bond_rows = "".join(texts(c)[2] for c in codes)
    if bond_rows:
        parts += [_BOND_HEAD, bond_rows, "#\n"]
    ex = table.extra
    entity = (
        np.asarray(ex["label_entity_id"], np.int32)
        if "label_entity_id" in ex
        else np.ones(n, np.int32)
    )
    alt = np.full(n, ".", "U1")  # atomworks drops the altloc
    auth_seq = table.res_id.astype(
        np.int32
    )  # atomworks writes the residue number twice
    ids = (
        np.asarray(ex["atom_id"], np.int32)
        if "atom_id" in ex
        else np.arange(1, n + 1, dtype=np.int32)
    )
    charge = (
        np.asarray(ex["charge"], np.int32) if "charge" in ex else np.zeros(n, np.int32)
    )
    xyz = np.ascontiguousarray(table.coord, np.float32)
    items = (
        "group_PDB",
        "type_symbol",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_entity_id",
        "label_seq_id",
        "pdbx_PDB_ins_code",
        "auth_seq_id",
        "auth_comp_id",
        "auth_asym_id",
        "auth_atom_id",
        "id",
        "B_iso_or_equiv",
        "occupancy",
        "pdbx_formal_charge",
        "atom_array_index",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "pdbx_PDB_model_num",
    )
    cols = [
        ("s", np.where(table.hetero, "HETATM", "ATOM"), "?"),
        ("s", table.element, "?"),
        ("s", table.atom_name, "?"),
        ("s", alt, "."),
        ("s", table.res_name, "?"),
        ("s", table.chain_id, "?"),
        ("i", entity),
        ("i", table.res_id.astype(np.int32)),
        ("s", table.ins_code, "."),
        ("i", auth_seq),
        ("s", table.res_name, "?"),
        ("s", table.chain_id, "?"),
        ("s", table.atom_name, "?"),
        ("i", ids),
        ("d", table.b_factor, 2),
        ("d", table.occupancy, 2),
        ("s", np.where(charge == 0, "?", np.char.mod("%+d", charge)), "?"),
        ("i", np.arange(n, dtype=np.int32)),
        ("f", xyz[:, 0], 3),
        ("f", xyz[:, 1], 3),
        ("f", xyz[:, 2], 3),
        ("c", "1"),
    ]
    parts += ["loop_\n" + "".join(f"_atom_site.{k}\n" for k in items)]
    body = _rows(cols, n, {})
    atom_rows = "".join(texts(c)[1] for c in codes)
    out = "".join(parts).encode() + body + b"#\n"
    if atom_rows:
        out += (_ATOM_HEAD + atom_rows + "#\n").encode()
    return out


def write_cif_file(
    path: str | Path, table: AtomTable, texts: CcdTexts, **kwargs: object
) -> Path:
    """Write :func:`cif_text` to ``path``."""
    path = Path(path)
    kwargs.setdefault("entry_id", path.name)
    path.write_bytes(cif_text(table, texts, **kwargs))  # type: ignore[arg-type]
    return path


@functools.lru_cache(maxsize=1)
def _user() -> str:
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return "unknown_user"
