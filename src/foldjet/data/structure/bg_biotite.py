"""The ``biotite`` subset BoltzGen (and the ``hydride`` package it calls) uses, on the native structure core.

Registered by :func:`foldjet.data.structure.bg_compat.install` as ``biotite``, ``biotite.structure``,
``biotite.structure.{error,info,sasa,io,io.pdbx,io.pdb}``.  ``AtomArray`` / ``BondList`` / ``BondType`` are
``foldjet.data.structure.atomarray``'s; the CCD lookups come from the native CCD block index; ``sasa`` and ``hbond``
are the native kernels of ``foldjet.data.structure.geom`` (branch ``io-geom``).

Every name here is compared with biotite 2.0.0 in the scratch environment (``~/fj-io-bench/bg/bt_cmp.py``).
Names BoltzGen does not call are absent and raise when called (``bg_compat._Missing``).
"""

from __future__ import annotations

import numpy as np

from foldjet.data.structure import bg_tables
from foldjet.data.structure.atomarray import AtomArray, BondList, BondType
from foldjet.data.structure.radii import (
    bonds_in_residue,
    link_type,
    vdw_radius_protor,
    vdw_radius_single,
)

PACKAGES = (
    "biotite",
    "biotite.structure",
    "biotite.structure.error",
    "biotite.structure.sasa",
    "biotite.structure.info",
    "biotite.structure.io",
    "biotite.structure.io.pdbx",
    "biotite.structure.io.pdb",
)


class BadStructureError(ValueError):
    """``biotite.structure.error.BadStructureError``."""


# ------------------------------------------------------------------------------------- structure
class AtomArrayStack:
    """Models of one structure: ``coord`` ``[M, N, 3]`` and the annotations of the first model."""

    def __init__(self, arrays: list[AtomArray]) -> None:
        self._arrays = arrays

    def __len__(self) -> int:
        return len(self._arrays)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return AtomArrayStack(self._arrays[i])
        return self._arrays[i]

    def stack_depth(self) -> int:
        return len(self._arrays)

    def array_length(self) -> int:
        return len(self._arrays[0]) if self._arrays else 0

    @property
    def coord(self) -> np.ndarray:
        return np.stack([a.coord for a in self._arrays])

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._arrays[0], name)


def get_residue_starts(array, add_exclusive_stop: bool = False) -> np.ndarray:
    return array.get_residue_starts(add_exclusive_stop=add_exclusive_stop)


def get_chain_starts(array, add_exclusive_stop: bool = False) -> np.ndarray:
    return array.get_chain_starts(add_exclusive_stop=add_exclusive_stop)


def filter_canonical_amino_acids(array) -> np.ndarray:
    return np.isin(array.res_name, bg_tables.CANONICAL_AA)


def displacement(atoms1, atoms2, box=None) -> np.ndarray:
    if box is not None:
        from foldjet.data.structure.bg_gemmi import NotImplementedInCompat

        raise NotImplementedInCompat("biotite.structure.displacement(box=...)")
    a = np.asarray(getattr(atoms1, "coord", atoms1))
    b = np.asarray(getattr(atoms2, "coord", atoms2))
    return b - a if a.ndim <= b.ndim else -(a - b)


_PEPTIDE_LINKS = ("L-PEPTIDE LINKING", "PEPTIDE LINKING")
_NUCLEOTIDE_LINKS = ("RNA LINKING", "DNA LINKING")


def connect_via_residue_names(
    atoms, inter_residue: bool = True, custom_bond_dict=None
) -> BondList:
    """Bonds of every residue from the CCD, plus the peptide / phosphodiester bonds between neighbours."""
    if custom_bond_dict is not None:
        from foldjet.data.structure.bg_gemmi import NotImplementedInCompat

        raise NotImplementedInCompat("connect_via_residue_names(custom_bond_dict=...)")
    n = len(atoms)
    starts = atoms.get_residue_starts(add_exclusive_stop=True)
    res_names = atoms.res_name
    atom_names = atoms.atom_name.tolist()
    rows: list[tuple[int, int, int]] = []
    info: dict[str, list] = {}
    for s, e in zip(starts[:-1].tolist(), starts[1:].tolist(), strict=True):
        rn = str(res_names[s])
        bonds = info.get(rn)
        if bonds is None:
            bonds = info[rn] = [
                (a, b, int(t)) for (a, b), t in bonds_in_residue(rn).items()
            ]
        if not bonds:
            continue
        index: dict[str, int] = {}
        for k in range(s, e):
            index.setdefault(atom_names[k], k)
        for a, b, t in bonds:
            i = index.get(a)
            j = index.get(b)
            if i is not None and j is not None:
                rows.append((i, j, t))
    inter_rows: list[tuple[int, int, int]] = []
    if inter_residue and len(starts) > 2:
        chain = atoms.chain_id
        res_id = atoms.res_id
        links = [link_type(str(res_names[s])) for s in starts[:-1].tolist()]
        for r in range(len(starts) - 2):
            s0, e0 = int(starts[r]), int(starts[r + 1])
            s1, e1 = int(starts[r + 1]), int(starts[r + 2])
            if chain[s1] != chain[s0] or res_id[s1] - res_id[s0] > 1:
                continue
            l0, l1 = links[r], links[r + 1]
            if l0 in _PEPTIDE_LINKS and l1 in _PEPTIDE_LINKS:
                a, b = "C", "N"
            elif l0 in _NUCLEOTIDE_LINKS and l1 in _NUCLEOTIDE_LINKS:
                a, b = "O3'", "P"
            else:
                continue
            ia = next((k for k in range(s0, e0) if atom_names[k] == a), None)
            ib = next((k for k in range(s1, e1) if atom_names[k] == b), None)
            if ia is not None and ib is not None:
                inter_rows.append((ia, ib, int(BondType.SINGLE)))
    intra = np.array(rows, np.int64).reshape(-1, 3)
    return OrderedBondList(n, intra).merge(
        OrderedBondList(n, np.array(inter_rows, np.int64).reshape(-1, 3))
    )


def _first_occurrences(rows: np.ndarray) -> np.ndarray:
    """Pairs as (low, high); a repeated pair keeps its first row; row order is the order of first appearance."""
    if len(rows) == 0:
        return rows.reshape(0, 3)
    low = np.minimum(rows[:, 0], rows[:, 1])
    high = np.maximum(rows[:, 0], rows[:, 1])
    key = low.astype(np.int64) << 32 | high.astype(np.int64)
    _, first = np.unique(key, return_index=True)
    first.sort()
    return np.stack([low[first], high[first], rows[first, 2]], axis=1)


class OrderedBondList(BondList):
    """``biotite`` 2.0's ``BondList``: rows stay in the order given (first occurrence of a pair wins)."""

    def __init__(self, atom_count: int, bonds: np.ndarray | None = None) -> None:
        super().__init__(atom_count)
        if bonds is not None:
            bonds = np.asarray(bonds)
            if bonds.ndim != 2 or bonds.shape[1] not in (2, 3):
                message = "bonds must have shape (n, 2) or (n, 3)"
                raise ValueError(message)
            if bonds.shape[1] == 2:
                bonds = np.concatenate(
                    [bonds, np.zeros((len(bonds), 1), bonds.dtype)], axis=1
                )
            bonds = bonds.astype(np.int64)
            if len(bonds) and bonds[:, :2].max() >= atom_count:
                message = "Index exceeds the number of atoms"
                raise ValueError(message)
            self._bonds = _first_occurrences(bonds)

    def as_array(self) -> np.ndarray:
        return self._bonds.astype(np.uint32)

    def copy(self) -> OrderedBondList:
        out = OrderedBondList(self._atom_count)
        out._bonds = self._bonds.copy()
        return out

    def merge(self, other: BondList) -> OrderedBondList:
        out = OrderedBondList(self._atom_count)
        out._bonds = _first_occurrences(np.concatenate([other._bonds, self._bonds]))
        return out

    def __getitem__(self, index):
        n = self._atom_count
        if isinstance(index, slice):
            index = np.arange(n)[index]
        index = np.asarray(index)
        if index.dtype == bool:
            index = np.flatnonzero(index)
        new_of_old = np.full(n, -1, np.int64)
        new_of_old[index] = np.arange(len(index))
        rows = self._bonds
        keep = (new_of_old[rows[:, 0]] >= 0) & (new_of_old[rows[:, 1]] >= 0)
        out = OrderedBondList(len(index))
        out._bonds = _first_occurrences(
            np.stack(
                [new_of_old[rows[keep, 0]], new_of_old[rows[keep, 1]], rows[keep, 2]],
                axis=1,
            )
        )
        return out

    def get_all_bonds(self) -> tuple[np.ndarray, np.ndarray]:
        """``(indices int32, types int8)`` ``[n_atoms, max(4, max degree)]`` padded with ``-1``, in bond order."""
        n = self._atom_count
        rows = self._bonds
        deg = np.zeros(n, np.int64)
        if len(rows):
            np.add.at(deg, rows[:, 0], 1)
            np.add.at(deg, rows[:, 1], 1)
        width = max(4, int(deg.max()) if n else 0)
        idx = np.full((n, width), -1, np.int32)
        typ = np.full((n, width), -1, np.int8)
        fill = np.zeros(n, np.int64)
        for a, b, t in rows.tolist():
            idx[a, fill[a]] = b
            typ[a, fill[a]] = t
            fill[a] += 1
            idx[b, fill[b]] = a
            typ[b, fill[b]] = t
            fill[b] += 1
        return idx, typ


def _geom():
    """TEMPORARY ADAPTER: the native sasa / hbond kernels of branch ``io-geom`` (``foldjet.data.structure.geom``).

    Until that branch is merged, ``$FJ_GEOM_SRC`` may point at a checkout of it (its ``src`` directory);
    otherwise calling ``sasa`` / ``hbond`` raises.
    """
    try:
        from foldjet.data.structure import geom

        return geom
    except ImportError:
        pass
    from foldjet.data.structure.bg_gemmi import NotImplementedInCompat

    message = "biotite.structure.sasa/hbond need foldjet.data.structure.geom (branch io-geom); not merged here"
    raise NotImplementedInCompat(message)


def sasa(array, *args, **kwargs):
    return _geom().sasa(array, *args, **kwargs)


def hbond(atoms, *args, **kwargs):
    return _geom().hbond(atoms, *args, **kwargs)


# ------------------------------------------------------------------------------------- io.pdbx
class CIFFile:
    """``pdbx.CIFFile`` for what BoltzGen does with it: ``read`` and then ``get_structure``."""

    def __init__(self, native) -> None:
        self._native = native

    @classmethod
    def read(cls, path) -> CIFFile:
        from foldjet.data.structure.io import read_cif_block

        return cls(read_cif_block(str(path)))


def get_structure(
    pdbx_file,
    model=None,
    data_block=None,
    altloc="first",
    extra_fields=None,
    use_author_fields=True,
    include_bonds=False,
):
    """All models (``model=None``) of the first block as an :class:`AtomArrayStack`; one model as an AtomArray."""
    if altloc != "first" or extra_fields or include_bonds:
        from foldjet.data.structure.bg_gemmi import NotImplementedInCompat

        raise NotImplementedInCompat(
            "pdbx.get_structure(altloc / extra_fields / include_bonds)"
        )
    block = pdbx_file._native
    cat = "atom_site"
    n = block.nrows(cat)
    chain_item, seq_item, atom_item, comp_item = (
        ("auth_asym_id", "auth_seq_id", "auth_atom_id", "auth_comp_id")
        if use_author_fields
        else ("label_asym_id", "label_seq_id", "label_atom_id", "label_comp_id")
    )

    def strings(item: str) -> np.ndarray:
        return block.strings(cat, item)

    models = (
        block.ints(cat, "pdbx_PDB_model_num")
        if block.has(cat, "pdbx_PDB_model_num")
        else np.ones(n, np.int32)
    )
    x = block.floats(cat, "Cartn_x")
    y = block.floats(cat, "Cartn_y")
    z = block.floats(cat, "Cartn_z")
    fields = {
        "chain_id": strings(chain_item),
        "res_id": block.ints(cat, seq_item, null=-1),
        "ins_code": np.char.replace(strings("pdbx_PDB_ins_code"), "?", "")
        if block.has(cat, "pdbx_PDB_ins_code")
        else np.full(n, "", "U1"),
        "res_name": strings(comp_item),
        "hetero": strings("group_PDB") == "HETATM",
        "atom_name": strings(atom_item),
        "element": strings("type_symbol"),
    }
    arrays = []
    for m in np.unique(models):
        sel = models == m
        arr = AtomArray(int(sel.sum()))
        arr.coord = np.stack([x[sel], y[sel], z[sel]], axis=1).astype(np.float32)
        for k, v in fields.items():
            arr.set_annotation(k, v[sel])
        arrays.append(arr)
    if model is not None:
        return arrays[model - 1]
    return AtomArrayStack(arrays)


def populate(mods: dict) -> None:
    """Attach the implemented names to the registered modules."""
    from foldjet.data.structure import bg_compat

    S = mods["biotite.structure"]
    S.AtomArray = AtomArray
    S.AtomArrayStack = AtomArrayStack
    S.BondList = OrderedBondList
    S.BondType = BondType
    S.BadStructureError = BadStructureError
    S.get_residue_starts = get_residue_starts
    S.get_chain_starts = get_chain_starts
    S.filter_canonical_amino_acids = filter_canonical_amino_acids
    S.displacement = displacement
    S.connect_via_residue_names = connect_via_residue_names
    S.sasa = sasa
    S.hbond = hbond
    mods["biotite.structure.error"].BadStructureError = BadStructureError
    mods["biotite.structure.sasa"].sasa = sasa
    info = mods["biotite.structure.info"]
    info.vdw_radius_single = vdw_radius_single
    info.vdw_radius_protor = vdw_radius_protor
    info.bonds_in_residue = bonds_in_residue
    info.link_type = link_type
    pdbx = mods["biotite.structure.io.pdbx"]
    pdbx.CIFFile = CIFFile
    pdbx.get_structure = get_structure
    mods["biotite"].__version__ = "2.0.0"
    _ = bg_compat
