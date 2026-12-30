"""``AtomTable``: the structure-of-arrays container the design paths read and write.

A deliberately small stand-in for the ``AtomArray`` parts our code uses: equal-length numpy
columns (``coord``, ``chain_id``, ``res_id``, ``ins_code``, ``res_name``, ``atom_name``,
``element``, ``hetero``, ``occupancy``, ``b_factor``, ...) and a ``bonds`` array of
``(i, j, order)`` rows.  Indexing with a mask, slice or index array returns a new table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["AtomTable", "build_atom_table"]

_CORE = (
    "coord",
    "chain_id",
    "res_id",
    "ins_code",
    "res_name",
    "atom_name",
    "element",
    "hetero",
    "occupancy",
    "b_factor",
)


@dataclass
class AtomTable:
    """Columns of one model.  ``extra`` holds any further per-atom annotation columns."""

    coord: np.ndarray  # [N, 3] float32
    chain_id: np.ndarray
    res_id: np.ndarray
    ins_code: np.ndarray
    res_name: np.ndarray
    atom_name: np.ndarray
    element: np.ndarray
    hetero: np.ndarray
    occupancy: np.ndarray
    b_factor: np.ndarray
    extra: dict[str, np.ndarray] = field(default_factory=dict)
    bonds: np.ndarray | None = None  # [M, 3] int32 (a, b, order) or None

    def __len__(self) -> int:
        return len(self.coord)

    def array_length(self) -> int:
        """Number of atoms (``AtomArray`` spelling)."""
        return len(self)

    def get_annotation_categories(self) -> list[str]:
        """Names of the per-atom annotation columns."""
        return [c for c in _CORE if c != "coord"] + list(self.extra)

    def get_annotation(self, name: str) -> np.ndarray:
        """One annotation column by name."""
        return self.extra[name] if name in self.extra else getattr(self, name)

    def set_annotation(self, name: str, values: np.ndarray) -> None:
        """Add or replace an annotation column."""
        values = np.asarray(values)
        if len(values) != len(self):
            message = f"annotation {name!r}: {len(values)} values for {len(self)} atoms"
            raise ValueError(message)
        if name in _CORE and name != "coord":
            setattr(self, name, values)
        else:
            self.extra[name] = values

    def __getattr__(self, name: str) -> np.ndarray:
        # only reached for names that are not dataclass fields: the extra annotations
        extra = self.__dict__.get("extra", {})
        if name in extra:
            return extra[name]
        raise AttributeError(name)

    def __getitem__(self, index: object) -> AtomTable:
        index = _as_index(index, len(self))
        new_bonds = None
        if self.bonds is not None:
            new_bonds = _reindex_bonds(self.bonds, index, len(self))
        return AtomTable(
            **{c: getattr(self, c)[index] for c in _CORE},
            extra={k: v[index] for k, v in self.extra.items()},
            bonds=new_bonds,
        )

    def copy(self) -> AtomTable:
        """Deep copy."""
        return AtomTable(
            **{c: getattr(self, c).copy() for c in _CORE},
            extra={k: v.copy() for k, v in self.extra.items()},
            bonds=None if self.bonds is None else self.bonds.copy(),
        )

    def residue_starts(self, *, add_exclusive_stop: bool = False) -> np.ndarray:
        """Indices where ``(chain_id, res_id, ins_code, res_name)`` changes."""
        n = len(self)
        if n == 0:
            return np.zeros(1 if add_exclusive_stop else 0, np.int64)
        change = np.zeros(n, bool)
        change[0] = True
        for column in (self.chain_id, self.res_id, self.ins_code, self.res_name):
            change[1:] |= column[1:] != column[:-1]
        out = np.flatnonzero(change)
        if add_exclusive_stop:
            out = np.append(out, n)
        return out

    def chain_starts(self, *, add_exclusive_stop: bool = False) -> np.ndarray:
        """Indices where ``chain_id`` changes."""
        n = len(self)
        if n == 0:
            return np.zeros(1 if add_exclusive_stop else 0, np.int64)
        out = np.concatenate(
            [[0], np.flatnonzero(self.chain_id[1:] != self.chain_id[:-1]) + 1]
        )
        return np.append(out, n) if add_exclusive_stop else out


def _as_index(index: object, n: int) -> object:
    if isinstance(index, slice):
        return index
    return np.asarray(index)


def _reindex_bonds(bonds: np.ndarray, index: object, n: int) -> np.ndarray:
    """Bonds among the kept atoms, renumbered."""
    if isinstance(index, slice):
        keep = np.zeros(n, bool)
        keep[index] = True
        new = np.full(n, -1, np.int64)
        new[keep] = np.arange(keep.sum())
    elif index.dtype == bool:
        new = np.full(n, -1, np.int64)
        new[index] = np.arange(index.sum())
    else:  # an index array: first occurrence wins, repeats are not supported for bonds
        new = np.full(n, -1, np.int64)
        new[index] = np.arange(len(index))
    a, b = new[bonds[:, 0]], new[bonds[:, 1]]
    ok = (a >= 0) & (b >= 0)
    return np.stack([a[ok], b[ok], bonds[ok, 2]], axis=1).astype(bonds.dtype)


def build_atom_table(
    *,
    coord: np.ndarray,
    chain_id: np.ndarray | str,
    res_id: np.ndarray | int,
    res_name: np.ndarray | str,
    atom_name: np.ndarray | str,
    element: np.ndarray | str | None = None,
    b_factor: np.ndarray | float = 0.0,
    occupancy: np.ndarray | float = 1.0,
    hetero: np.ndarray | bool = False,
    ins_code: np.ndarray | str = "",
) -> AtomTable:
    """Build one table from ``[N, 3]`` coordinates and per-atom (or scalar) annotations.

    The one way a model turns its own arrays into a table for
    :func:`foldjet.data.structure.write_pdb`, :func:`~foldjet.data.structure.pdb_bytes` and
    :func:`~foldjet.data.structure.write_cif`, instead of formatting records itself.
    ``element`` defaults to the first letter of the atom name (the PDB convention for
    protein heavy atoms). Numpy only, so a writer process that must not import torch
    can use it.
    """
    coord = np.ascontiguousarray(coord, np.float32).reshape(-1, 3)
    n = len(coord)

    def column(value: object, dtype: object) -> np.ndarray:
        array = np.asarray(value)
        if array.ndim == 0:
            array = np.full(n, array)
        if len(array) != n:
            message = f"{len(array)} values for {n} atoms"
            raise ValueError(message)
        return np.ascontiguousarray(array.astype(dtype))

    names = column(atom_name, "U6")
    if element is None:
        elements = np.array([str(name)[:1] for name in names], dtype="U2")
    else:
        elements = column(element, "U2")
    return AtomTable(
        coord=coord,
        chain_id=column(chain_id, "U4"),
        res_id=column(res_id, np.int32),
        ins_code=column(ins_code, "U1"),
        res_name=column(res_name, "U5"),
        atom_name=names,
        element=column(elements, "U2"),
        hetero=column(hetero, bool),
        occupancy=column(occupancy, np.float64),
        b_factor=column(b_factor, np.float64),
    )
