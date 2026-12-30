"""``AtomArray`` and ``BondList``: the container the design paths (and, through compat adapters,
upstream code written for biotite) work on.

The semantics follow ``biotite.structure`` for what upstream uses: columnar numpy annotations
reachable as attributes, ``coord`` ``[N, 3]``, an optional ``BondList``, a ``box``, slicing with a
slice / boolean mask / index array (bonds among the kept atoms are renumbered), concatenation with
``+`` (the annotation sets must agree), ``copy``, ``get_annotation(_categories)``,
``set_annotation``/``add_annotation``/``del_annotation``, residue and chain starts.

No biotite import. Hot loops (residue starts, bond renumbering) are numpy; the native layer takes
the ones that profile as hot.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import IntEnum

import numpy as np

__all__ = ["AtomArray", "BondList", "BondType", "concatenate"]

_DEFAULTS: dict[str, tuple[str, object]] = {
    "chain_id": ("U4", ""),
    "res_id": ("i4", 0),
    "ins_code": ("U1", ""),
    "res_name": ("U5", ""),
    "hetero": ("?", False),
    "atom_name": ("U6", ""),
    "element": ("U2", ""),
}


class BondType(IntEnum):
    """``biotite.structure.BondType`` numbering."""

    ANY = 0
    SINGLE = 1
    DOUBLE = 2
    TRIPLE = 3
    QUADRUPLE = 4
    AROMATIC_SINGLE = 5
    AROMATIC_DOUBLE = 6
    AROMATIC_TRIPLE = 7
    AROMATIC = 9
    COORDINATION = 8


class BondList:
    """Bonds as rows ``(atom_i, atom_j, type)`` over ``atom_count`` atoms (``uint32`` / ``uint8`` semantics)."""

    def __init__(self, atom_count: int, bonds: np.ndarray | None = None) -> None:
        self._atom_count = int(atom_count)
        if bonds is None:
            self._bonds = np.zeros((0, 3), np.int64)
        else:
            bonds = np.asarray(bonds)
            if bonds.ndim != 2 or bonds.shape[1] not in (2, 3):
                message = "bonds must have shape (n, 2) or (n, 3)"
                raise ValueError(message)
            if bonds.shape[1] == 2:
                bonds = np.concatenate(
                    [bonds, np.zeros((len(bonds), 1), bonds.dtype)], axis=1
                )
            self._bonds = bonds.astype(np.int64).copy()
            if len(self._bonds) and self._bonds[:, :2].max() >= self._atom_count:
                message = "Index exceeds the number of atoms"
                raise ValueError(message)
            self._canonicalise()

    def _canonicalise(self) -> None:
        """Pairs as ``(low, high)`` in insertion order; a repeated pair keeps its first row (biotite)."""
        b = self._bonds
        if len(b) == 0:
            return
        low, high = np.minimum(b[:, 0], b[:, 1]), np.maximum(b[:, 0], b[:, 1])
        key = low * (self._atom_count + 1) + high
        _, first = np.unique(key, return_index=True)
        first.sort()
        self._bonds = np.stack([low[first], high[first], b[first, 2]], axis=1)

    # -- biotite API subset
    def as_array(self) -> np.ndarray:
        """``[M, 3]`` copy of the bond rows."""
        return self._bonds.copy()

    def get_atom_count(self) -> int:
        """Number of atoms the list is defined over."""
        return self._atom_count

    def __len__(self) -> int:
        return len(self._bonds)

    def copy(self) -> BondList:
        """Independent copy."""
        out = BondList(self._atom_count)
        out._bonds = self._bonds.copy()
        return out

    def add_bond(self, i: int, j: int, bond_type: int = BondType.ANY) -> None:
        """Add (or re-type) one bond."""
        if max(i, j) >= self._atom_count or min(i, j) < 0:
            message = "Index exceeds the number of atoms"
            raise IndexError(message)
        low, high = min(i, j), max(i, j)
        hit = np.flatnonzero((self._bonds[:, 0] == low) & (self._bonds[:, 1] == high))
        if len(hit):  # an existing pair is re-typed in place
            self._bonds[hit[0], 2] = int(bond_type)
        else:
            self._bonds = np.concatenate(
                [self._bonds, np.array([[low, high, int(bond_type)]], np.int64)]
            )

    def remove_bond(self, i: int, j: int) -> None:
        """Remove the bond between ``i`` and ``j`` (either order)."""
        low, high = min(i, j), max(i, j)
        keep = ~((self._bonds[:, 0] == low) & (self._bonds[:, 1] == high))
        self._bonds = self._bonds[keep]

    def _adjacency(self) -> tuple:
        """``(bond array, count, row ids per atom in bond-array order, per-atom offsets)``; retyping a row in place keeps it valid."""
        b = self._bonds
        cache = self.__dict__.get("_adj")
        if cache is None or cache[0] is not b or cache[1] != len(b):
            atoms = np.concatenate([b[:, 0], b[:, 1]])
            rows = np.concatenate([np.arange(len(b)), np.arange(len(b))])
            order = np.lexsort((rows, atoms))
            starts = np.searchsorted(atoms[order], np.arange(self._atom_count + 1))
            cache = (b, len(b), rows[order], starts)
            self.__dict__["_adj"] = cache
        return cache

    def csr(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(offsets, partners, types)`` of every atom's bonds (int64), in bond-array order."""
        b, _, rows, starts = self._adjacency()
        atom_of = np.repeat(np.arange(self._atom_count), np.diff(starts))
        partner = np.where(b[rows, 0] == atom_of, b[rows, 1], b[rows, 0])
        return (
            starts.astype(np.int64),
            partner.astype(np.int64),
            b[rows, 2].astype(np.int64),
        )

    def get_bonds(self, atom_index: int) -> tuple[np.ndarray, np.ndarray]:
        """``(partners, types)`` of one atom, in bond-array order."""
        b = self._bonds
        cache = self._adjacency()
        rows, starts = cache[2], cache[3]
        hit = rows[starts[atom_index] : starts[atom_index + 1]]
        partners = np.where(b[hit, 0] == atom_index, b[hit, 1], b[hit, 0])
        return partners.astype(np.uint32), b[hit, 2].astype(np.uint8)

    def merge(self, other: BondList) -> BondList:
        """Union of both lists, ``other``'s bonds first (biotite): its type wins for a shared pair."""
        if other._atom_count != self._atom_count:
            message = "Both bond lists must be defined over the same atom count"
            raise ValueError(message)
        out = BondList(self._atom_count)
        out._bonds = np.concatenate([other._bonds, self._bonds])
        out._canonicalise()
        return out

    def __add__(self, other: BondList) -> BondList:
        """Concatenation: ``other``'s atoms follow this list's."""
        out = BondList(self._atom_count + other._atom_count)
        shifted = other._bonds.copy()
        shifted[:, :2] += self._atom_count
        out._bonds = np.concatenate([self._bonds, shifted])
        return out

    def __getitem__(self, index: object) -> BondList:
        """Bonds among the selected atoms, renumbered (slice, boolean mask or index array)."""
        n = self._atom_count
        if isinstance(index, slice):
            kept = np.arange(n)[index]
        else:
            arr = np.asarray(index)
            kept = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(np.int64)
        new = np.full(n, -1, np.int64)
        # a repeated index keeps its first position, as biotite does for its (unique) selections
        new[kept[::-1]] = np.arange(len(kept))[::-1]
        a, b = new[self._bonds[:, 0]], new[self._bonds[:, 1]]
        ok = (a >= 0) & (b >= 0)
        out = BondList(len(kept))
        out._bonds = np.stack([a[ok], b[ok], self._bonds[ok, 2]], axis=1)
        if not (
            len(kept) < 2 or np.all(kept[1:] > kept[:-1])
        ):  # an increasing selection keeps pairs ordered and unique
            out._canonicalise()
        return out

    def bond_set(self) -> set[tuple[int, int, int]]:
        """``{(low, high, type)}``."""
        return {(int(a), int(b), int(t)) for a, b, t in self._bonds}


class AtomArray:
    """Atoms as columns. ``array.coord`` ``[N, 3]``; every other column is an annotation."""

    def __init__(self, length: int, *, _defaults: bool = True) -> None:
        object.__setattr__(self, "_n", int(length))
        object.__setattr__(self, "_annot", {})
        object.__setattr__(
            self,
            "coord",
            np.full((int(length), 3), np.nan, np.float32) if _defaults else None,
        )
        object.__setattr__(self, "bonds", None)
        object.__setattr__(self, "box", None)
        if _defaults:
            for name, (dtype, fill) in _DEFAULTS.items():
                self._annot[name] = np.full(int(length), fill, dtype)

    # -- attribute access: annotations
    def __getattr__(self, name: str) -> np.ndarray:
        annot = self.__dict__.get("_annot")
        if annot is not None and name in annot:
            return annot[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value: object) -> None:
        if name == "coord":
            value = np.asarray(value, np.float32)
            if value.shape != (self._n, 3):
                message = f"coord must have shape ({self._n}, 3), got {value.shape}"
                raise ValueError(message)
            object.__setattr__(self, "coord", value)
        elif name in ("bonds", "box"):
            object.__setattr__(self, name, value)
        elif name in self._annot:
            self.set_annotation(name, value)
        else:
            object.__setattr__(self, name, value)

    # -- biotite API subset
    def __len__(self) -> int:
        return self._n

    def array_length(self) -> int:
        """Number of atoms."""
        return self._n

    def stack_depth(self) -> int:
        """0: a single model (an ``AtomArrayStack`` has the model count)."""
        return 0

    def get_annotation_categories(self) -> list[str]:
        """Names of all annotation columns."""
        return list(self._annot)

    def get_annotation(self, name: str) -> np.ndarray:
        """One annotation column."""
        return self._annot[name]

    def set_annotation(self, name: str, values: object) -> None:
        """Replace or add a column (length must match)."""
        arr = np.asarray(values)
        if arr.ndim == 0 or len(arr) != self._n:
            message = f"annotation {name!r}: {arr.shape} values for {self._n} atoms"
            raise IndexError(message)
        old = self._annot.get(name)
        if old is not None:
            arr = arr.astype(
                np.promote_types(old.dtype, arr.dtype), copy=False
            )  # biotite: keep the wider dtype
        self._annot[name] = arr

    def add_annotation(self, name: str, dtype: object) -> None:
        """Add a zero-filled column of ``dtype`` (biotite semantics)."""
        if name in self._annot:
            return
        self._annot[name] = np.zeros(self._n, np.dtype(dtype))

    def del_annotation(self, name: str) -> None:
        """Remove a column."""
        del self._annot[name]

    def copy(self) -> AtomArray:
        """Deep copy."""
        out = AtomArray(self._n, _defaults=False)
        object.__setattr__(out, "coord", self.coord.copy())
        out._annot.update({k: v.copy() for k, v in self._annot.items()})
        object.__setattr__(
            out, "bonds", None if self.bonds is None else self.bonds.copy()
        )
        object.__setattr__(out, "box", None if self.box is None else self.box.copy())
        return out

    def __getitem__(self, index: object) -> AtomArray:
        if isinstance(index, (int, np.integer)):
            index = [int(index)]
        if not isinstance(index, slice):
            index = np.asarray(index)
            if index.dtype == bool and len(index) != self._n:
                message = "boolean mask has the wrong length"
                raise IndexError(message)
        coord = self.coord[index]
        out = AtomArray(len(coord), _defaults=False)
        object.__setattr__(out, "coord", coord)
        out._annot.update({k: v[index] for k, v in self._annot.items()})
        object.__setattr__(
            out, "bonds", None if self.bonds is None else self.bonds[index]
        )
        object.__setattr__(out, "box", None if self.box is None else self.box.copy())
        return out

    def __add__(self, other: AtomArray) -> AtomArray:
        return concatenate([self, other])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AtomArray) or len(other) != len(self):
            return False
        if set(self._annot) != set(other._annot):
            return False
        if not np.array_equal(self.coord, other.coord, equal_nan=True):
            return False
        if any(
            not np.array_equal(self._annot[k], other._annot[k]) for k in self._annot
        ):
            return False
        a, b = self.bonds, other.bonds
        return (a is None and b is None) or (
            a is not None and b is not None and a.bond_set() == b.bond_set()
        )

    __hash__ = None  # type: ignore[assignment]

    # -- structure helpers
    def get_residue_starts(
        self, *, add_exclusive_stop: bool = False, include_res_name: bool = True
    ) -> np.ndarray:
        """Indices where ``(chain_id, res_id, ins_code, res_name)`` changes (biotite 1.0.1 rule).

        ``include_res_name=False`` is the biotite 1.6 rule: ``(chain_id, res_id, ins_code)`` only.
        """
        n = self._n
        if n == 0:
            return np.zeros(1 if add_exclusive_stop else 0, np.int64)
        change = np.zeros(n, bool)
        change[0] = True
        for name in ("chain_id", "res_id", "ins_code") + (
            ("res_name",) if include_res_name else ()
        ):
            col = self._annot[name]
            change[1:] |= col[1:] != col[:-1]
        out = np.flatnonzero(change)
        return np.append(out, n) if add_exclusive_stop else out

    def get_chain_starts(self, *, add_exclusive_stop: bool = False) -> np.ndarray:
        """Indices where ``chain_id`` changes."""
        n = self._n
        if n == 0:
            return np.zeros(1 if add_exclusive_stop else 0, np.int64)
        out = np.concatenate(
            [[0], np.flatnonzero(self.chain_id[1:] != self.chain_id[:-1]) + 1]
        )
        return np.append(out, n) if add_exclusive_stop else out

    def mask(self, expr: str) -> np.ndarray:
        from foldjet.data.structure import aw_query

        return aw_query.mask(self, expr)

    def query(self, expr: str) -> AtomArray:
        from foldjet.data.structure import aw_query

        return aw_query.query(self, expr)

    def idxs(self, expr: str) -> np.ndarray:
        from foldjet.data.structure import aw_query

        return aw_query.idxs(self, expr)


def concatenate(arrays: Iterable[AtomArray]) -> AtomArray:
    """Atoms of all arrays in order; the annotation sets must be the same (bonds are joined)."""
    arrays = list(arrays)
    names = set(arrays[0]._annot)
    for a in arrays[1:]:
        if set(a._annot) != names:
            message = "The annotation categories must be equal for concatenation"
            raise ValueError(message)
    out = AtomArray(sum(len(a) for a in arrays))
    object.__setattr__(out, "coord", np.concatenate([a.coord for a in arrays]))
    out._annot.clear()
    for name in arrays[0]._annot:
        out._annot[name] = np.concatenate([a._annot[name] for a in arrays])
    if any(a.bonds is not None for a in arrays):
        bonds = BondList(0)
        for a in arrays:
            bonds = bonds + (a.bonds if a.bonds is not None else BondList(len(a)))
        object.__setattr__(out, "bonds", bonds)
    object.__setattr__(out, "box", arrays[0].box)
    return out
