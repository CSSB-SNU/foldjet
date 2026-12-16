"""The ``biotite`` surface PXDesign (and the Protenix modules it imports) uses, on FoldJet's own container.

``install()`` registers module objects under the ``biotite.*`` names upstream imports, so unmodified
upstream code runs without the real package (``sys.modules`` entries only; nothing on disk is touched).
What is implemented follows ``biotite`` 1.0.1 (the version Protenix/PXDesign are built on), name by
name, with an equality test against it for every implemented name; a name that is imported but never
called resolves to a stub that raises a clear error when CALLED, never at import.

No ``biotite`` import anywhere in this file.  Code written from reading the documented behaviour and
the reference implementation's results, not pasted.

Layout: 1. container (``AtomArray``, ``Atom``, ``BondList``), 2. ``biotite.structure`` functions,
3. CIF containers and ``pdbx.convert`` helpers, 4. CCD-backed bonds / components, 5. ``install``.
"""

from __future__ import annotations

import itertools
import numbers
import sys
import types
from collections.abc import Callable, Iterator, MutableMapping
from enum import IntEnum

import numpy as np

from foldjet.structure import atomarray as _base

__all__ = ["Atom", "AtomArray", "BondList", "BondType", "install"]

class BondType(IntEnum):
    """``biotite.structure.BondType`` of 1.0.1 (eight members)."""

    ANY = 0
    SINGLE = 1
    DOUBLE = 2
    TRIPLE = 3
    QUADRUPLE = 4
    AROMATIC_SINGLE = 5
    AROMATIC_DOUBLE = 6
    AROMATIC_TRIPLE = 7

    def without_aromaticity(self) -> BondType:
        """The bond type with the aromatic flag dropped."""
        if self == BondType.AROMATIC_SINGLE:
            return BondType.SINGLE
        if self == BondType.AROMATIC_DOUBLE:
            return BondType.DOUBLE
        if self == BondType.AROMATIC_TRIPLE:
            return BondType.TRIPLE
        return self


# ---------------------------------------------------------------------------------------------
# 1. container
# ---------------------------------------------------------------------------------------------


def _positive_index_array(index: np.ndarray, length: int) -> np.ndarray:
    index = index.copy()
    shape = index.shape
    flat = index.reshape(-1)
    neg = flat < 0
    flat[neg] = length + flat[neg]
    if (flat < 0).any():
        message = f"Index {flat.min()} is out of range for an atom count of {length}"
        raise IndexError(message)
    if (flat >= length).any():
        message = f"Index {flat.max()} is out of range for an atom count of {length}"
        raise IndexError(message)
    return flat.reshape(shape)


def _positive_index(index: int, length: int) -> int:
    if index < 0:
        index += length
    if index < 0 or index >= length:
        message = f"Index {index} is out of range for an atom count of {length}"
        raise IndexError(message)
    return index


class BondList(_base.BondList):
    """Bonds as ``uint32`` rows ``(i, j, type)``; the lower index first, the first of a duplicate pair kept."""

    def __init__(self, atom_count: int, bonds: np.ndarray | None = None) -> None:
        self._atom_count = int(atom_count)
        if bonds is not None and len(bonds) > 0:
            if bonds.ndim != 2:
                message = "Expected a 2D-ndarray for input bonds"
                raise ValueError(message)
            rows = np.zeros((bonds.shape[0], 3), np.uint32)
            if bonds.shape[1] == 3:
                rows[:, :2] = np.sort(_positive_index_array(bonds[:, :2], self._atom_count), axis=1)
                if (bonds[:, 2] >= len(BondType)).any():
                    message = f"BondType {np.max(bonds[:, 2])} is invalid"
                    raise ValueError(message)
                rows[:, 2] = bonds[:, 2]
            elif bonds.shape[1] == 2:
                rows[:, :2] = np.sort(_positive_index_array(bonds[:, :2], self._atom_count), axis=1)
            else:
                message = "Input array containing bonds must be either of shape (n,2) or (n,3)"
                raise ValueError(message)
            self._bonds = rows
            self._remove_redundant_bonds()
            self._max_bonds_per_atom = self._get_max_bonds_per_atom()
        else:
            self._bonds = np.zeros((0, 3), np.uint32)
            self._max_bonds_per_atom = 0

    # -- internals
    def _remove_redundant_bonds(self) -> None:
        b = self._bonds
        if len(b) < 2:
            return
        key = b[:, 0].astype(np.uint64) * np.uint64(max(self._atom_count, 1)) + b[:, 1].astype(np.uint64)
        _, first = np.unique(key, return_index=True)
        if len(first) != len(b):
            first.sort()
            self._bonds = b[first]

    def _get_max_bonds_per_atom(self) -> int:
        if len(self._bonds) == 0:
            return 0
        return int(np.bincount(self._bonds[:, :2].reshape(-1), minlength=self._atom_count).max())

    # -- API
    def copy(self) -> BondList:
        out = BondList(self._atom_count)
        out._bonds = self._bonds.copy()
        out._max_bonds_per_atom = self._max_bonds_per_atom
        return out

    def as_array(self) -> np.ndarray:
        return self._bonds.copy()

    def as_set(self) -> set[tuple[int, int, int]]:
        return {(int(a), int(b), int(t)) for a, b, t in self._bonds}

    def bond_set(self) -> set[tuple[int, int, int]]:
        return self.as_set()

    def get_atom_count(self) -> int:
        return self._atom_count

    def get_bond_count(self) -> int:
        return len(self._bonds)

    def __len__(self) -> int:
        return len(self._bonds)

    def offset_indices(self, offset: int) -> None:
        self._bonds[:, :2] += np.uint32(offset)
        self._atom_count += offset

    def get_bonds(self, atom_index: int) -> tuple[np.ndarray, np.ndarray]:
        index = _positive_index(int(atom_index), self._atom_count)
        b = self._bonds
        first = b[:, 0] == index
        second = b[:, 1] == index
        hit = first | second
        partners = np.where(first[hit], b[hit, 1], b[hit, 0]).astype(np.uint32)
        return partners, b[hit, 2].astype(np.uint8)

    def get_all_bonds(self) -> tuple[np.ndarray, np.ndarray]:
        width = self._max_bonds_per_atom
        bonds = np.full((self._atom_count, width), -1, np.int32)
        types = np.full((self._atom_count, width), -1, np.int8)
        b = self._bonds
        if len(b):
            # each bond appends to both atoms, in bond order: sort the (atom, bond-row) pairs
            atoms = np.concatenate([b[:, 0], b[:, 1]]).astype(np.int64)
            other = np.concatenate([b[:, 1], b[:, 0]]).astype(np.int32)
            kind = np.concatenate([b[:, 2], b[:, 2]]).astype(np.int8)
            row = np.concatenate([np.arange(len(b)), np.arange(len(b))])
            side = np.concatenate([np.zeros(len(b)), np.ones(len(b))])
            # a bond from an atom to itself writes one slot and advances two (as the reference does)
            loop = b[:, 0] == b[:, 1]
            weight = np.where(np.concatenate([loop, loop]), 2, 1)
            drop = np.concatenate([np.zeros(len(b), bool), loop])
            atoms, other, kind, row, side, weight = (x[~drop] for x in (atoms, other, kind, row, side, weight))
            order = np.lexsort((side, row, atoms))
            atoms, other, kind, weight = atoms[order], other[order], kind[order], weight[order]
            first = np.concatenate([[0], np.flatnonzero(atoms[1:] != atoms[:-1]) + 1])
            counts = np.diff(np.append(first, len(atoms)))
            run = np.cumsum(weight) - weight
            slot = run - np.repeat(run[first], counts)
            bonds[atoms, slot] = other
            types[atoms, slot] = kind
        return bonds, types

    def adjacency_matrix(self) -> np.ndarray:
        matrix = np.zeros((self._atom_count, self._atom_count), bool)
        matrix[self._bonds[:, 0], self._bonds[:, 1]] = True
        matrix[self._bonds[:, 1], self._bonds[:, 0]] = True
        return matrix

    def add_bond(self, atom_index1: int, atom_index2: int, bond_type: int = BondType.ANY) -> None:
        if int(bond_type) >= len(BondType) or int(bond_type) < 0:
            message = f"BondType {bond_type} is invalid"
            raise ValueError(message)
        i1 = _positive_index(int(atom_index1), self._atom_count)
        i2 = _positive_index(int(atom_index2), self._atom_count)
        if i1 > i2:
            i1, i2 = i2, i1
        b = self._bonds
        hit = np.flatnonzero((b[:, 0] == i1) & (b[:, 1] == i2))
        if len(hit):
            b[hit[0], 2] = int(bond_type)
        else:
            self._bonds = np.append(b, np.array([(i1, i2, int(bond_type))], np.uint32), axis=0)
            self._max_bonds_per_atom = self._get_max_bonds_per_atom()

    def remove_bond(self, atom_index1: int, atom_index2: int) -> None:
        i1 = _positive_index(int(atom_index1), self._atom_count)
        i2 = _positive_index(int(atom_index2), self._atom_count)
        if i1 > i2:
            i1, i2 = i2, i1
        b = self._bonds
        self._bonds = b[~((b[:, 0] == i1) & (b[:, 1] == i2))]

    def remove_bonds_to(self, atom_index: int) -> None:
        index = _positive_index(int(atom_index), self._atom_count)
        b = self._bonds
        self._bonds = b[(b[:, 0] != index) & (b[:, 1] != index)]

    def merge(self, bond_list: BondList) -> BondList:
        return BondList(
            max(self._atom_count, bond_list._atom_count),
            np.concatenate([bond_list.as_array(), self.as_array()], axis=0),
        )

    def __add__(self, bond_list: BondList) -> BondList:
        merged = np.concatenate([self._bonds, bond_list._bonds])
        merged[len(self._bonds) :, :2] += np.uint32(self._atom_count)
        out = BondList(self._atom_count + bond_list._atom_count)
        out._bonds = merged
        out._max_bonds_per_atom = max(self._max_bonds_per_atom, bond_list._max_bonds_per_atom)
        return out

    def __getitem__(self, index: object) -> object:
        if isinstance(index, numbers.Integral):
            return self.get_bonds(int(index))
        b = self._bonds.copy()
        n = self._atom_count
        if isinstance(index, np.ndarray) and index.dtype == bool:
            mask = index
            offsets = np.cumsum(~mask, dtype=np.uint32)
            keep = mask[b[:, 0]] & mask[b[:, 1]]
            b[:, 0] -= offsets[b[:, 0]]
            b[:, 1] -= offsets[b[:, 1]]
            out = BondList(int(mask.sum()))
            out._bonds = b[keep]
            out._max_bonds_per_atom = out._get_max_bonds_per_atom()
            return out
        if isinstance(index, np.ndarray) and np.issubdtype(index.dtype, np.integer):
            picked = index
        else:
            picked = np.arange(n, dtype=np.uint32)[index]
        picked = _positive_index_array(np.asarray(picked), n)
        inverse = np.full(n, -1, np.int32)
        if len(np.unique(picked)) != len(picked):
            message = "Duplicate indices are not supported"
            raise NotImplementedError(message)
        inverse[picked] = np.arange(len(picked), dtype=np.int32)
        new1, new2 = inverse[b[:, 0]], inverse[b[:, 1]]
        keep = (new1 != -1) & (new2 != -1)
        b[:, 0] = new1.astype(np.uint32)
        b[:, 1] = new2.astype(np.uint32)
        b = b[keep]
        b[:, :2] = np.sort(b[:, :2], axis=1)
        out = BondList(len(picked))
        out._bonds = b
        out._max_bonds_per_atom = out._get_max_bonds_per_atom()
        return out

    def __eq__(self, item: object) -> bool:
        if not isinstance(item, _base.BondList):
            return False
        return self._atom_count == item._atom_count and self.as_set() == item.as_set()

    __hash__ = None  # type: ignore[assignment]

    def __contains__(self, item: tuple[int, int]) -> bool:
        i, j = sorted((int(item[0]), int(item[1])))
        b = self._bonds
        return bool(((b[:, 0] == i) & (b[:, 1] == j)).any())

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter(self._bonds)

    def __str__(self) -> str:
        return str(self._bonds)


class Atom:
    """One atom: ``coord`` and annotations as attributes."""

    def __init__(self, coord: object, **kwargs: object) -> None:
        object.__setattr__(self, "_annot", {})
        self._annot["chain_id"] = ""
        self._annot["res_id"] = 0
        self._annot["ins_code"] = ""
        self._annot["res_name"] = ""
        self._annot["hetero"] = False
        self._annot["atom_name"] = ""
        self._annot["element"] = ""
        if "kwargs" in kwargs:
            kwargs = kwargs["kwargs"]  # type: ignore[assignment]
        for name, annotation in kwargs.items():
            self._annot[name] = annotation
        coord = np.array(coord, dtype=np.float32)
        if coord.shape != (3,):
            message = "Position must be ndarray with shape (3,)"
            raise ValueError(message)
        object.__setattr__(self, "coord", coord)

    @property
    def shape(self) -> tuple:
        return ()

    def __getattr__(self, attr: str) -> object:
        annot = self.__dict__.get("_annot", {})
        if attr in annot:
            return annot[attr]
        message = f"'{type(self).__name__}' object has no attribute '{attr}'"
        raise AttributeError(message)

    def __setattr__(self, attr: str, value: object) -> None:
        if attr in ("_annot", "coord"):
            object.__setattr__(self, attr, value)
        else:
            self._annot[attr] = value

    def __eq__(self, item: object) -> bool:
        if not isinstance(item, Atom):
            return False
        if not np.array_equal(self.coord, item.coord):
            return False
        if self._annot.keys() != item._annot.keys():
            return False
        return all(self._annot[k] == item._annot[k] for k in self._annot)

    __hash__ = None  # type: ignore[assignment]

    def copy(self) -> Atom:
        return Atom(self.coord, **self._annot)

    def __str__(self) -> str:
        hetero = "HET" if self.hetero else ""
        return (
            f"{hetero:3} {self.chain_id:3} {self.res_id:5d}{self.ins_code:1} {self.res_name:3} "
            f"{self.atom_name:6} {self.element:2}     {self.coord[0]:8.3f} {self.coord[1]:8.3f} {self.coord[2]:8.3f}"
        )


_BIOTITE_DEFAULTS = (
    ("chain_id", "U4"),
    ("res_id", int),
    ("ins_code", "U1"),
    ("res_name", "U5"),
    ("hetero", bool),
    ("atom_name", "U6"),
    ("element", "U2"),
)


class AtomArray(_base.AtomArray):
    """``biotite.structure.AtomArray`` (single model): annotations as attributes, ``coord`` ``[N, 3]``, ``bonds``, ``box``."""

    def __init__(self, length: int) -> None:
        object.__setattr__(self, "_n", int(length))
        object.__setattr__(self, "_annot", {})
        object.__setattr__(self, "coord", np.full((int(length), 3), np.nan, np.float32))
        object.__setattr__(self, "bonds", None)
        object.__setattr__(self, "box", None)
        for name, dtype in _BIOTITE_DEFAULTS:
            self._annot[name] = np.zeros(int(length), dtype=dtype)

    # -- attribute validation as in biotite
    def __setattr__(self, attr: str, value: object) -> None:
        if attr == "coord":
            if not isinstance(value, np.ndarray):
                message = "Value must be ndarray of floats"
                raise TypeError(message)
            if value.ndim != 2:
                message = "A 2-dimensional ndarray is expected for an AtomArray"
                raise ValueError(message)
            if value.shape[-2] != self._n:
                message = f"Expected array length {self._n}, but got {len(value)}"
                raise ValueError(message)
            if value.shape[-1] != 3:
                message = "Expected 3 coordinates for each atom"
                raise TypeError(message)
            object.__setattr__(self, "coord", value.astype(np.float32, copy=False))
        elif attr == "bonds":
            if isinstance(value, _base.BondList):
                if value.get_atom_count() != self._n:
                    message = f"Array length is {self._n}, but bond list has {value.get_atom_count()} atoms"
                    raise ValueError(message)
                object.__setattr__(self, "bonds", value)
            elif value is None:
                object.__setattr__(self, "bonds", None)
            else:
                message = "Value must be 'BondList'"
                raise TypeError(message)
        elif attr == "box":
            if isinstance(value, np.ndarray):
                if value.ndim != 2:
                    message = "A 2-dimensional ndarray is expected for an AtomArray"
                    raise ValueError(message)
                if value.shape[-2:] != (3, 3):
                    message = "Box must be a 3x3 matrix (three vectors)"
                    raise TypeError(message)
                object.__setattr__(self, "box", value.astype(np.float32, copy=False))
            elif value is None:
                object.__setattr__(self, "box", None)
            else:
                message = "Box must be ndarray of floats or None"
                raise TypeError(message)
        elif attr == "_annot":
            object.__setattr__(self, attr, value)
        elif attr in self._annot:
            self.set_annotation(attr, value)
        else:
            object.__setattr__(self, attr, value)

    def __getattr__(self, attr: str) -> np.ndarray:
        annot = self.__dict__.get("_annot")
        if annot is not None and attr in annot:
            return annot[attr]
        message = f"'{type(self).__name__}' object has no attribute '{attr}'"
        raise AttributeError(message)

    @property
    def shape(self) -> tuple[int]:
        return (self._n,)

    # -- annotations
    def add_annotation(self, category: str, dtype: object) -> None:
        category = str(category)
        annot = self._annot
        if category not in annot:
            annot[category] = np.zeros(self._n, dtype=dtype)
        elif np.can_cast(annot[category].dtype, dtype):
            annot[category] = annot[category].astype(dtype)
        elif np.can_cast(dtype, annot[category].dtype):
            pass
        else:
            message = f"Cannot cast '{category}' with dtype '{annot[category].dtype}' into '{dtype}'"
            raise ValueError(message)

    def set_annotation(self, category: str, array: object) -> None:
        array = np.asarray(array)
        if len(array) != self._n:
            message = f"Expected array length {self._n}, but got {len(array)}"
            raise IndexError(message)
        annot = self._annot
        if category in annot:
            annot[category] = array.astype(np.promote_types(annot[category].dtype, array.dtype), copy=False)
        else:
            annot[category] = array

    def del_annotation(self, category: str) -> None:
        if category in self._annot:
            del self._annot[str(category)]

    def get_annotation(self, category: str) -> np.ndarray:
        if category not in self._annot:
            message = f"Annotation category '{category}' is not existing"
            raise ValueError(message)
        return self._annot[category]

    def equal_annotation_categories(self, item: object) -> bool:
        return sorted(self._annot) == sorted(item._annot)  # type: ignore[attr-defined]

    def equal_annotations(self, item: object) -> bool:
        if not isinstance(item, AtomArray) or not self.equal_annotation_categories(item):
            return False
        return all(np.array_equal(self._annot[k], item._annot[k]) for k in self._annot)

    # -- elements
    def get_atom(self, index: int) -> Atom:
        kwargs = {name: values[index] for name, values in self._annot.items()}
        return Atom(coord=self.coord[index], kwargs=kwargs)

    def __iter__(self) -> Iterator[Atom]:
        for i in range(self._n):
            yield self.get_atom(i)

    def _subarray(self, index: object) -> AtomArray:
        coord = self.coord[..., index, :]
        out = AtomArray(coord.shape[-2])
        object.__setattr__(out, "coord", coord)
        if self.bonds is not None:
            object.__setattr__(out, "bonds", self.bonds[index])
        if self.box is not None:
            object.__setattr__(out, "box", self.box)
        for name, values in self._annot.items():
            out._annot[name] = values[index]
        return out

    def __getitem__(self, index: object) -> object:
        if isinstance(index, numbers.Integral):
            return self.get_atom(int(index))
        if isinstance(index, tuple):
            if len(index) == 2 and index[0] is Ellipsis:
                return self.__getitem__(index[1])
            message = "'AtomArray' does not accept multidimensional indices"
            raise IndexError(message)
        return self._subarray(index)

    def __setitem__(self, index: object, atom: Atom) -> None:
        if not isinstance(index, (numbers.Integral, np.ndarray)):
            message = f"Index must be integer, not '{type(index).__name__}'"
            raise TypeError(message)
        for name in self._annot:
            self._annot[name][index] = atom._annot[name]
        self.coord[..., index, :] = atom.coord

    def __delitem__(self, index: int) -> None:
        if not isinstance(index, numbers.Integral):
            message = f"Index must be integer, not '{type(index).__name__}'"
            raise TypeError(message)
        for name in self._annot:
            self._annot[name] = np.delete(self._annot[name], index, axis=0)
        object.__setattr__(self, "coord", np.delete(self.coord, index, axis=-2))
        object.__setattr__(self, "_n", self.coord.shape[-2])
        if self.bonds is not None:
            mask = np.ones(self.bonds.get_atom_count(), bool)
            mask[index] = False
            object.__setattr__(self, "bonds", self.bonds[mask])

    def __add__(self, array: AtomArray) -> AtomArray:
        if not isinstance(array, AtomArray):
            message = "Can only concatenate two arrays or two stacks"
            raise TypeError(message)
        out = AtomArray(self._n + array._n)
        object.__setattr__(out, "coord", np.concatenate((self.coord, array.coord), axis=-2))
        for category in self._annot:
            if category in array._annot:
                out._annot[category] = np.concatenate((self._annot[category], array._annot[category]))
        if self.bonds is not None or array.bonds is not None:
            b1 = self.bonds if self.bonds is not None else BondList(self._n)
            b2 = array.bonds if array.bonds is not None else BondList(array._n)
            object.__setattr__(out, "bonds", b1 + b2)
        if self.box is not None:
            object.__setattr__(out, "box", np.copy(self.box))
        return out

    def copy(self) -> AtomArray:
        out = AtomArray(self._n)
        object.__setattr__(out, "coord", np.copy(self.coord))
        out._annot.clear()
        for name, values in self._annot.items():
            out._annot[name] = np.copy(values)
        if self.box is not None:
            object.__setattr__(out, "box", np.copy(self.box))
        if self.bonds is not None:
            object.__setattr__(out, "bonds", self.bonds.copy())
        return out

    def __eq__(self, item: object) -> bool:
        if not isinstance(item, AtomArray) or not self.equal_annotations(item):
            return False
        if self.bonds != item.bonds:
            return False
        if self.box is None:
            if item.box is not None:
                return False
        elif not np.array_equal(self.box, item.box):
            return False
        return np.array_equal(self.coord, item.coord)

    __hash__ = None  # type: ignore[assignment]

    def __str__(self) -> str:
        return "\n".join(str(atom) for atom in self)

    # the base class' helpers (they differ from biotite's rules): use the module functions
    def get_residue_starts(self, *, add_exclusive_stop: bool = False) -> np.ndarray:
        return get_residue_starts(self, add_exclusive_stop=add_exclusive_stop)

    def get_chain_starts(self, *, add_exclusive_stop: bool = False) -> np.ndarray:
        return get_chain_starts(self, add_exclusive_stop=add_exclusive_stop)

    def stack_depth(self) -> int:  # type: ignore[override]
        message = "'AtomArray' object has no attribute 'stack_depth'"
        raise AttributeError(message)


# ---------------------------------------------------------------------------------------------
# 2. biotite.structure functions
# ---------------------------------------------------------------------------------------------


def get_residue_starts(array: AtomArray, add_exclusive_stop: bool = False) -> np.ndarray:
    change = (
        (array.chain_id[1:] != array.chain_id[:-1])
        | (array.res_id[1:] != array.res_id[:-1])
        | (array.ins_code[1:] != array.ins_code[:-1])
        | (array.res_name[1:] != array.res_name[:-1])
    )
    starts = np.where(change)[0] + 1
    if add_exclusive_stop:
        return np.concatenate(([0], starts, [array.array_length()]))
    return np.concatenate(([0], starts))


def get_chain_starts(array: AtomArray, add_exclusive_stop: bool = False) -> np.ndarray:
    change = (np.diff(array.res_id) < 0) | (array.chain_id[1:] != array.chain_id[:-1])
    starts = np.where(change)[0] + 1
    if add_exclusive_stop:
        return np.concatenate(([0], starts, [array.array_length()]))
    return np.concatenate(([0], starts))


def get_residues(array: AtomArray) -> tuple[np.ndarray, np.ndarray]:
    starts = get_residue_starts(array)
    return array.res_id[starts], array.res_name[starts]


def segment_iter(array: AtomArray, starts: np.ndarray) -> Iterator[AtomArray]:
    for i in range(len(starts) - 1):
        yield array[..., starts[i] : starts[i + 1]]


def residue_iter(array: AtomArray) -> Iterator[AtomArray]:
    return segment_iter(array, get_residue_starts(array, add_exclusive_stop=True))


def apply_segment_wise(starts: np.ndarray, data: np.ndarray, function: Callable, axis: int | None) -> np.ndarray:
    processed = None
    for i in range(len(starts) - 1):
        segment = data[starts[i] : starts[i + 1]]
        value = function(segment, axis=axis)
        if processed is None:
            if isinstance(value, np.ndarray):
                processed = np.zeros((len(starts) - 1, *value.shape), dtype=value.dtype)
            else:
                processed = np.zeros(len(starts) - 1, dtype=type(value))
        processed[i] = value
    return processed  # type: ignore[return-value]


def spread_segment_wise(starts: np.ndarray, input_data: np.ndarray) -> np.ndarray:
    out = np.zeros(starts[-1], dtype=input_data.dtype)
    for i in range(len(starts) - 1):
        out[starts[i] : starts[i + 1]] = input_data[i]
    return out


def spread_residue_wise(array: AtomArray, input_data: np.ndarray) -> np.ndarray:
    return spread_segment_wise(get_residue_starts(array, add_exclusive_stop=True), input_data)


def apply_residue_wise(array: AtomArray, data: np.ndarray, function: Callable, axis: int | None = None) -> np.ndarray:
    return apply_segment_wise(get_residue_starts(array, add_exclusive_stop=True), data, function, axis)


def find_connected(bond_list: BondList, root: int, as_mask: bool = False) -> np.ndarray:
    all_bonds, _ = bond_list.get_all_bonds()
    n = bond_list.get_atom_count()
    if root >= n:
        message = f"Root atom index {root} is out of bounds for bond list representing {n} atoms"
        raise ValueError(message)
    seen = np.zeros(n, bool)
    stack = [int(root)]
    while stack:
        node = stack.pop()
        if seen[node]:
            continue
        seen[node] = True
        stack.extend(int(x) for x in all_bonds[node] if x != -1 and not seen[x])
    return seen.astype(np.uint8) if as_mask else np.where(seen)[0]


def get_molecule_indices(array: object) -> list[np.ndarray]:
    if isinstance(array, _base.BondList):
        bonds = array
    elif isinstance(array, _base.AtomArray):
        if array.bonds is None:
            message = "An associated BondList is required"
            raise ValueError(message)
        bonds = array.bonds
    else:
        message = f"Expected a 'BondList', 'AtomArray' or 'AtomArrayStack', not '{type(array).__name__}'"
        raise TypeError(message)
    out = []
    visited = np.zeros(bonds.get_atom_count(), bool)
    while not visited.all():
        root = np.argmin(visited)
        connected = find_connected(bonds, root)
        visited[connected] = True
        out.append(connected)
    return out


def repeat(atoms: AtomArray, coord: np.ndarray) -> AtomArray:
    if coord.ndim != 3:
        message = f"Expected 3 dimensions for the coordinate array, got {coord.ndim}"
        raise ValueError(message)
    repetitions = len(coord)
    length = atoms.array_length() * repetitions
    repeated = AtomArray(length)
    repeated.coord = coord.reshape((length, 3))
    for category in atoms.get_annotation_categories():
        repeated.set_annotation(category, np.tile(atoms.get_annotation(category), repetitions))
    if atoms.bonds is not None:
        bonds = atoms.bonds.copy()
        for _ in range(repetitions - 1):
            bonds += atoms.bonds
        repeated.bonds = bonds
    if atoms.box is not None:
        repeated.box = atoms.box.copy()
    return repeated


def matrix_rotate(v: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    ndim = v.ndim
    if ndim > 2:
        shape = v.shape
        v = v.reshape(-1, 3)
    v = np.dot(matrix, v.T).T
    if ndim > 2:
        v = v.reshape(*shape)
    return v


def vectors_from_unitcell(len_a: float, len_b: float, len_c: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    a_x = len_a
    b_x = len_b * np.cos(gamma)
    b_y = len_b * np.sin(gamma)
    c_x = len_c * np.cos(beta)
    c_y = len_c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    c_z = np.sqrt(len_c * len_c - c_x * c_x - c_y * c_y)
    box = np.array([[a_x, 0, 0], [b_x, b_y, 0], [c_x, c_y, c_z]], dtype=np.float32)
    tol = 1e-4 * (len_a + len_b + len_c)
    box[np.abs(box) < tol] = 0
    return box


# ---------------------------------------------------------------------------------------------
# 3. CIF containers (biotite.structure.io.pdbx) and the pdbx.convert helpers
# ---------------------------------------------------------------------------------------------


class InvalidFileError(Exception):
    """``biotite.InvalidFileError``."""


class BadStructureError(Exception):
    """``biotite.structure.BadStructureError``."""


class MaskValue(IntEnum):
    PRESENT = 0
    INAPPLICABLE = 1
    MISSING = 2


def _arrayfy(data: object) -> np.ndarray:
    if not isinstance(data, (list, tuple, np.ndarray)) or isinstance(data, str):
        data = [data]
    elif len(data) == 0:
        message = "Array must contain at least one element"
        raise ValueError(message)
    return np.asarray(data)


_PX_READY = []


def _px_lib():  # noqa: ANN202
    """The native library with the ``fj_px_*`` prototypes set (once)."""
    import ctypes as C  # noqa: N812, PLC0415

    from foldjet.structure._lib import lib  # noqa: PLC0415

    dll = lib()
    if not _PX_READY:
        vp, sz = C.c_void_p, C.c_size_t
        dll.fj_px_span_info.argtypes = [vp, vp, sz, vp, vp, vp]
        dll.fj_px_span_info.restype = None
        dll.fj_px_span_ucs4.argtypes = [vp, vp, sz, vp, C.c_int64]
        dll.fj_px_span_ucs4.restype = None
        _PX_READY.append(True)
    return dll


def _fix_text(value: str) -> str:
    """A multi-line text field as the reference parser hands it over: lines are stripped (the first one only
    at its end), empty lines and lines starting with ``#`` are dropped."""
    lines = value.split("\n")
    out = [lines[0].rstrip()]
    out.extend(line.strip() for line in lines[1:] if line.strip() and line[0] != "#")
    return "\n".join(out)


def _native_strings(block: object, category: str, item: str) -> np.ndarray:
    """One column of a natively parsed block as a numpy ``U`` array (``?`` / ``.`` kept)."""
    import ctypes as C  # noqa: N812, PLC0415

    from foldjet.structure._lib import ptr  # noqa: PLC0415

    spans = block.spans(category, item)
    n = len(spans)
    if n == 0:
        return np.zeros(0, "U1")
    dll = _px_lib()
    buf = block._buf  # noqa: SLF001
    maxlen, nonascii, has_nl = C.c_int64(), C.c_int32(), C.c_int32()
    dll.fj_px_span_info(buf.address, ptr(spans), n, C.byref(maxlen), C.byref(nonascii), C.byref(has_nl))
    if nonascii.value or has_nl.value:
        values = [C.string_at(buf.address + int(s["off"]), int(s["len"]) & 0x3FFFFFFF).decode() for s in spans]
        if has_nl.value:
            values = [_fix_text(v) if "\n" in v else v for v in values]
        return np.array(values)
    width = max(1, maxlen.value)
    out = np.empty(n, f"U{width}")
    dll.fj_px_span_ucs4(buf.address, ptr(spans), n, out.ctypes.data, width)
    return out


class CIFData:
    def __init__(self, array: object, dtype: object = None) -> None:
        self._array = _arrayfy(array)
        if np.issubdtype(self._array.dtype, np.object_):
            message = "Object arrays are not supported"
            raise ValueError(message)
        if dtype is not None:
            self._array = self._array.astype(dtype)

    @property
    def array(self) -> np.ndarray:
        return self._array

    def __len__(self) -> int:
        return len(self._array)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, type(self)) and np.array_equal(self._array, other._array)

    __hash__ = None  # type: ignore[assignment]


class CIFColumn:
    def __init__(self, data: object, mask: object = None) -> None:
        if not isinstance(data, CIFData):
            data = CIFData(data, str)
        if mask is None:
            mask = np.full(len(data), MaskValue.PRESENT, dtype=np.uint8)
            mask[data.array == "."] = MaskValue.INAPPLICABLE
            mask[data.array == "?"] = MaskValue.MISSING
            mask = None if np.all(mask == MaskValue.PRESENT) else CIFData(mask)
        else:
            if not isinstance(mask, CIFData):
                mask = CIFData(mask, np.uint8)
            if len(mask) != len(data):
                message = f"Data has length {len(data)}, but mask has length {len(mask)}"
                raise IndexError(message)
        self._data = data
        self._mask = mask

    @property
    def data(self) -> CIFData:
        return self._data

    @property
    def mask(self) -> CIFData | None:
        return self._mask

    def as_item(self) -> str:
        if self._mask is None:
            return self._data.array.item()
        mask = self._mask.array.item()
        if mask == MaskValue.PRESENT:
            item = self._data.array.item()
            if isinstance(item, float):
                return f"{item:.3f}"
            return str(item)
        if mask == MaskValue.INAPPLICABLE:
            return "."
        return "?"

    def as_array(self, dtype: object = str, masked_value: object = None) -> np.ndarray:
        if self._mask is None:
            return self._data.array.astype(dtype, copy=False)
        if np.issubdtype(dtype, np.str_):
            if np.issubdtype(self._data.array.dtype, np.floating):
                array = np.array([f"{e:.3f}" for e in self._data.array], dtype=dtype)
            else:
                array = self._data.array.astype(dtype, copy=True)
            fill_inapplicable = "." if masked_value is None else masked_value
            fill_missing = "?" if masked_value is None else masked_value
            array[self._mask.array == MaskValue.INAPPLICABLE] = fill_inapplicable
            array[self._mask.array == MaskValue.MISSING] = fill_missing
            return array
        if masked_value is None:
            array = np.zeros(len(self._data), dtype=dtype)
        else:
            array = np.full(len(self._data), masked_value, dtype=dtype)
        present = self._mask.array == MaskValue.PRESENT
        array[present] = self._data.array[present].astype(dtype)
        return array

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, type(self)) and self._data == other._data and self._mask == other._mask

    __hash__ = None  # type: ignore[assignment]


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


class CIFCategory(MutableMapping):
    """A category: named columns, from a dict or (when read) lazily from the native parse of a block."""

    def __init__(self, columns: dict | None = None, name: str | None = None, *, _native: tuple | None = None) -> None:
        self._name = name
        self._native = _native  # (CifBlock, category name, [item names])
        self._row_count = None
        if _native is not None:
            self._columns: dict[str, CIFColumn] = {}
        elif columns is None:
            self._columns = {}
        else:
            self._columns = {k: (c if isinstance(c, CIFColumn) else CIFColumn(c)) for k, c in columns.items()}

    # -- native-backed storage
    def _materialise(self) -> None:
        if self._native is not None:
            block, cat, items = self._native
            self._columns = {k: self._columns[k] if k in self._columns else CIFColumn(_native_strings(block, cat, k)) for k in items}
            self._native = None

    @property
    def name(self) -> str | None:
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        self._name = name

    @property
    def row_count(self) -> int:
        if self._row_count is None:
            if self._native is not None:
                block, cat, _ = self._native
                self._row_count = block.nrows(cat)
            else:
                self._row_count = len(next(iter(self.values())))
        return self._row_count

    # -- mapping
    def __getitem__(self, key: str) -> CIFColumn:
        col = self._columns.get(key)
        if col is not None:
            return col
        if self._native is not None and key in self._native[2]:
            block, cat, _ = self._native
            col = CIFColumn(_native_strings(block, cat, key))
            self._columns[key] = col
            return col
        raise KeyError(key)

    def __setitem__(self, key: str, column: object) -> None:
        self._materialise()
        if not isinstance(column, CIFColumn):
            column = CIFColumn(column)
        self._columns[key] = column

    def __delitem__(self, key: str) -> None:
        self._materialise()
        if len(self._columns) == 1:
            message = "At least one column must remain"
            raise ValueError(message)
        del self._columns[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._native[2] if self._native is not None else self._columns)

    def __len__(self) -> int:
        return len(self._native[2]) if self._native is not None else len(self._columns)

    def __contains__(self, key: object) -> bool:
        if self._native is not None:
            return key in self._native[2]
        return key in self._columns

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, type(self)) or set(self.keys()) != set(other.keys()):
            return False
        return all(self[k] == other[k] for k in self.keys())

    __hash__ = None  # type: ignore[assignment]

    # -- text
    def serialize(self) -> str:
        if self._name is None:
            message = "Category name is required"
            raise ValueError(message)
        self._materialise()
        if not self._columns:
            message = "At least one column is required"
            raise ValueError(message)
        for column_name, column in self.items():
            if self._row_count is None:
                self._row_count = len(column)
            elif len(column) != self._row_count:
                message = (
                    f"All columns must have the same length, but '{column_name}' has length {len(column)}, "
                    f"while the first column has row_count {self._row_count}"
                )
                raise ValueError(message)
        if self._row_count == 0:
            message = "At least one row is required"
            raise ValueError(message)
        lines = self._serialize_single() if self._row_count == 1 else self._serialize_looped()
        lines.append("")
        return "\n".join(lines)

    def _serialize_single(self) -> list[str]:
        keys = ["_" + self._name + "." + name for name in self.keys()]
        req_len = max(len(key) for key in keys) + 3
        return [(key.ljust(req_len) + _escape(column.as_item())).strip() for key, column in zip(keys, self.values(), strict=True)]

    def _serialize_looped(self) -> list[str]:
        from foldjet.structure.biotite_speed import serialize_looped_native  # noqa: PLC0415

        lines = serialize_looped_native(self)
        if lines is not None:
            return lines
        key_lines = ["_" + self._name + "." + key + " " for key in self.keys()]
        arrays = [np.array([_escape(e) for e in column.as_array(str)]) for column in self.values()]
        widths = [a.dtype.itemsize // 4 + 1 for a in arrays]
        value_lines = []
        for i in range(self._row_count):
            line = "".join(a[i].ljust(widths[j]) for j, a in enumerate(arrays))
            value_lines.append(line.strip())
        return ["loop_", *key_lines, *value_lines]


class CIFBlock(MutableMapping):
    def __init__(self, categories: dict | None = None, *, _native: object = None) -> None:
        self._native = _native  # CifBlock
        self._categories: dict[str, CIFCategory] = {} if categories is None else categories
        self._names: list[str] | None = list(_native.categories()) if _native is not None else None

    def _materialise(self) -> None:
        if self._names is not None:
            self._categories = {k: self[k] for k in self._names}
            self._names = None
            self._native = None

    def serialize(self) -> str:
        self._materialise()
        parts = []
        for name, category in self._categories.items():
            category.name = name
            parts.append(category.serialize())
            parts.append("#\n")
        return "".join(parts)

    def __getitem__(self, key: str) -> CIFCategory:
        cat = self._categories.get(key)
        if cat is not None:
            return cat
        if self._names is not None and key in self._names:
            cat = CIFCategory(None, key, _native=(self._native, key, self._native.items(key)))
            self._categories[key] = cat
            return cat
        raise KeyError(key)

    def __setitem__(self, key: str, category: CIFCategory) -> None:
        if not isinstance(category, CIFCategory):
            message = f"Expected 'CIFCategory', but got '{type(category).__name__}'"
            raise TypeError(message)
        if self._names is not None:
            self._materialise()
        category.name = key
        self._categories[key] = category

    def __delitem__(self, key: str) -> None:
        self._materialise()
        del self._categories[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._names if self._names is not None else self._categories)

    def __len__(self) -> int:
        return len(self._names) if self._names is not None else len(self._categories)

    def __contains__(self, key: object) -> bool:
        if self._names is not None:
            return key in self._names
        return key in self._categories

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, type(self)) or set(self.keys()) != set(other.keys()):
            return False
        return all(self[k] == other[k] for k in self.keys())

    __hash__ = None  # type: ignore[assignment]


class CIFFile(MutableMapping):
    def __init__(self, blocks: dict | None = None, *, _lazy: tuple | None = None) -> None:
        self._blocks: dict[str, CIFBlock] = {} if blocks is None else blocks
        self._lazy = _lazy  # (_Buffer, {name: ordinal})

    @property
    def lines(self) -> list[str]:
        return self.serialize().splitlines()

    @property
    def block(self) -> CIFBlock:
        if len(self) != 1:
            message = "There are multiple blocks in the file"
            raise ValueError(message)
        return self[next(iter(self))]

    @classmethod
    def read(cls, file: object) -> CIFFile:
        if isinstance(file, (str, bytes, __import__("os").PathLike)):
            with open(file) as handle:  # noqa: PTH123
                text = handle.read()
        else:
            if not hasattr(file, "read") or isinstance(file.read(0), bytes):
                message = "A file opened in 'text' mode is required"
                raise TypeError(message)
            text = file.read()
        return cls.deserialize(text)

    @classmethod
    def deserialize(cls, text: str) -> CIFFile:
        import ctypes as C  # noqa: N812, PLC0415

        from foldjet.structure._lib import lib, ptr  # noqa: PLC0415
        from foldjet.structure.io import _Buffer  # noqa: PLC0415

        buf = _Buffer(text.encode())
        count = lib().fj_block_index(buf.address, buf.size, 1, None, None, 0) if buf.size else 0
        starts = np.empty(count, np.uint64)
        lengths = np.empty(count, np.uint32)
        if count:
            lib().fj_block_index(buf.address, buf.size, 1, ptr(starts), ptr(lengths), count)
        names = [C.string_at(buf.address + int(s) + 5, int(n)).decode() for s, n in zip(starts, lengths, strict=True)]
        out = cls({}, _lazy=(buf, {n: i for i, n in enumerate(names)}))
        out._order = names  # noqa: SLF001
        return out

    def serialize(self) -> str:
        parts = []
        for name in self:
            parts.append("data_" + name + "\n")
            parts.append("#\n")
            parts.append(self[name].serialize())
        parts.append("")
        return "".join(parts)

    def write(self, file: object) -> None:
        if isinstance(file, (str, bytes, __import__("os").PathLike)):
            with open(file, "w") as handle:  # noqa: PTH123
                handle.write(self.serialize())
        else:
            file.write(self.serialize())

    def __getitem__(self, key: str) -> CIFBlock:
        block = self._blocks.get(key)
        if block is not None:
            return block
        if self._lazy is not None and key in self._lazy[1]:
            from foldjet.structure.io import read_cif_block  # noqa: PLC0415

            buf, where = self._lazy
            block = CIFBlock(None, _native=read_cif_block(b"", block=where[key], buffer=buf))
            self._blocks[key] = block
            return block
        raise KeyError(key)

    def __setitem__(self, key: str, block: CIFBlock) -> None:
        if not isinstance(block, CIFBlock):
            message = f"Expected 'CIFBlock', but got '{type(block).__name__}'"
            raise TypeError(message)
        self._blocks[key] = block

    def __delitem__(self, key: str) -> None:
        self._blocks.pop(key, None)
        if self._lazy is not None:
            self._lazy[1].pop(key, None)
            self._order.remove(key)

    def __iter__(self) -> Iterator[str]:
        if self._lazy is not None:
            yield from (n for n in self._order if n in self._lazy[1])
            yield from (n for n in self._blocks if n not in self._lazy[1])
        else:
            yield from self._blocks

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __contains__(self, key: object) -> bool:
        return key in self._blocks or (self._lazy is not None and key in self._lazy[1])


PDBX_COVALENT_TYPES = [
    "covale",
    "covale_base",
    "covale_phosphate",
    "covale_sugar",
    "disulf",
    "modres",
    "modres_link",
    "metalc",
]
PDBX_BOND_ORDER_TO_TYPE = {
    "": BondType.ANY,
    "sing": BondType.SINGLE,
    "doub": BondType.DOUBLE,
    "trip": BondType.TRIPLE,
    "quad": BondType.QUADRUPLE,
}
PDBX_BOND_TYPE_TO_ORDER = {
    BondType.ANY: "",
    BondType.SINGLE: "sing",
    BondType.DOUBLE: "doub",
    BondType.TRIPLE: "trip",
    BondType.QUADRUPLE: "quad",
    BondType.AROMATIC_SINGLE: "sing",
    BondType.AROMATIC_DOUBLE: "doub",
    BondType.AROMATIC_TRIPLE: "trip",
}
COMP_BOND_ORDER_TO_TYPE = {
    ("SING", "N"): BondType.SINGLE,
    ("DOUB", "N"): BondType.DOUBLE,
    ("TRIP", "N"): BondType.TRIPLE,
    ("QUAD", "N"): BondType.QUADRUPLE,
    ("SING", "Y"): BondType.AROMATIC_SINGLE,
    ("DOUB", "Y"): BondType.AROMATIC_DOUBLE,
    ("TRIP", "Y"): BondType.AROMATIC_TRIPLE,
}
COMP_BOND_TYPE_TO_ORDER = {bond_type: order for order, bond_type in COMP_BOND_ORDER_TO_TYPE.items()}


def unitcell_from_vectors(box: np.ndarray) -> tuple:
    a, b, c = box[0], box[1], box[2]
    len_a, len_b, len_c = np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c)
    alpha = np.arccos(np.dot(b, c) / (len_b * len_c))
    beta = np.arccos(np.dot(a, c) / (len_a * len_c))
    gamma = np.arccos(np.dot(a, b) / (len_a * len_b))
    return len_a, len_b, len_c, alpha, beta, gamma


def get_segment_starts_for(starts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    indices = np.asarray(indices)
    length = starts[-1]
    starts = starts[:-1]
    if (indices < 0).any():
        message = "This function does not support negative indices"
        raise ValueError(message)
    if (indices >= length).any():
        index = np.min(np.where(indices >= length)[0])
        message = f"Index {index} is out of range for an atom array with length {length}"
        raise ValueError(message)
    return starts[np.searchsorted(starts, indices, side="right") - 1]


def get_residue_starts_for(array: AtomArray, indices: np.ndarray) -> np.ndarray:
    return get_segment_starts_for(get_residue_starts(array, add_exclusive_stop=True), indices)


def _filter(category: CIFCategory, index: object) -> CIFCategory:
    return CIFCategory(
        {
            key: CIFColumn(
                CIFData(column.data.array[index]),
                CIFData(column.mask.array[index]) if column.mask is not None else None,
            )
            for key, column in category.items()
        }
    )


def _get_or_fallback(category: CIFCategory, key: str, fallback_key: str) -> CIFColumn:
    if key not in category:
        import warnings  # noqa: PLC0415

        warnings.warn(
            f"Attribute '{key}' not found within 'atom_site' category. The fallback attribute '{fallback_key}' will be used instead",
            UserWarning,
            stacklevel=2,
        )
        try:
            return category[fallback_key]
        except KeyError as key_exc:
            message = f"Fallback attribute '{fallback_key}' not found within 'atom_site' category"
            raise InvalidFileError(message) from key_exc
    return category[key]


def _fill_annotations(array: AtomArray, atom_site: CIFCategory, extra_fields: set, use_author_fields: bool) -> None:
    prefix, alt_prefix = ("auth", "label") if use_author_fields else ("label", "auth")
    array.set_annotation("chain_id", _get_or_fallback(atom_site, f"{prefix}_asym_id", f"{alt_prefix}_asym_id").as_array(str))
    array.set_annotation("res_id", _get_or_fallback(atom_site, f"{prefix}_seq_id", f"{alt_prefix}_seq_id").as_array(int, -1))
    array.set_annotation("ins_code", atom_site["pdbx_PDB_ins_code"].as_array(str, ""))
    array.set_annotation("res_name", _get_or_fallback(atom_site, f"{prefix}_comp_id", f"{alt_prefix}_comp_id").as_array(str))
    array.set_annotation("hetero", atom_site["group_PDB"].as_array(str) == "HETATM")
    array.set_annotation("atom_name", _get_or_fallback(atom_site, f"{prefix}_atom_id", f"{alt_prefix}_atom_id").as_array(str))
    array.set_annotation("element", atom_site["type_symbol"].as_array(str))
    if "atom_id" in extra_fields:
        array.set_annotation("atom_id", atom_site["id"].as_array(int))
        extra_fields.remove("atom_id")
    if "b_factor" in extra_fields:
        array.set_annotation("b_factor", atom_site["B_iso_or_equiv"].as_array(float))
        extra_fields.remove("b_factor")
    if "occupancy" in extra_fields:
        array.set_annotation("occupancy", atom_site["occupancy"].as_array(float))
        extra_fields.remove("occupancy")
    if "charge" in extra_fields:
        array.set_annotation("charge", atom_site["pdbx_formal_charge"].as_array(int, 0))
        extra_fields.remove("charge")
    for field in extra_fields:
        array.set_annotation(field, atom_site[field].as_array(str))


def _get_struct_conn_col_name(col_name: str, partner: int) -> str:
    if col_name == "label_alt_id":
        return f"pdbx_ptnr{partner}_label_alt_id"
    if col_name.startswith("pdbx_"):
        return f"pdbx_ptnr{partner}_{col_name[5:]}"
    return f"ptnr{partner}_{col_name}"


def _find_matches(query_arrays: list, reference_arrays: list) -> np.ndarray:
    """For each query row the index of the reference row equal in every column (-1: none); two matches raise."""
    n_query = len(query_arrays[0])
    n_ref = len(reference_arrays[0])
    # one integer key per row of each side, built column by column on the joint value codes
    key_q = np.zeros(n_query, np.int64)
    key_r = np.zeros(n_ref, np.int64)
    for query, reference in zip(query_arrays, reference_arrays, strict=True):
        both = np.concatenate([query, reference]) if query.dtype == reference.dtype else np.concatenate([query.astype(reference.dtype), reference])
        _, codes = np.unique(both, return_inverse=True)
        codes = codes.reshape(-1)
        width = int(codes.max()) + 1 if len(codes) else 1
        key = np.concatenate([key_q, key_r]) * width + codes
        _, joint = np.unique(key, return_inverse=True)
        joint = joint.reshape(-1)
        key_q, key_r = joint[:n_query].astype(np.int64), joint[n_query:].astype(np.int64)
    order = np.argsort(key_r, kind="stable")
    sorted_r = key_r[order]
    left = np.searchsorted(sorted_r, key_q, side="left")
    right = np.searchsorted(sorted_r, key_q, side="right")
    count = right - left
    if np.any(count > 1):
        ambiguous = int(np.where(count > 1)[0][0])
        message = (
            f"The covalent bond in the 'struct_conn' category at index {ambiguous} cannot be unambiguously "
            f"assigned to atoms in the 'atom_site' category"
        )
        raise InvalidFileError(message)
    out = np.full(n_query, -1, dtype=int)
    hit = count == 1
    out[hit] = order[left[hit]]
    return out


def _parse_inter_residue_bonds(atom_site: CIFCategory, struct_conn: CIFCategory) -> BondList:
    identity = "1_555"
    columns = [
        "label_asym_id",
        "label_comp_id",
        "label_seq_id",
        "label_atom_id",
        "label_alt_id",
        "auth_asym_id",
        "auth_comp_id",
        "auth_seq_id",
        "pdbx_PDB_ins_code",
    ]
    covale_mask = np.isin(struct_conn["conn_type_id"].as_array(str), PDBX_COVALENT_TYPES)
    if "ptnr1_symmetry" in struct_conn:
        covale_mask &= struct_conn["ptnr1_symmetry"].as_array(str, identity) == identity
    if "ptnr2_symmetry" in struct_conn:
        covale_mask &= struct_conn["ptnr2_symmetry"].as_array(str, identity) == identity
    atom_indices = [None, None]
    for i in range(2):
        reference_arrays = []
        query_arrays = []
        for col_name in columns:
            sc_name = _get_struct_conn_col_name(col_name, i + 1)
            if col_name not in atom_site or sc_name not in struct_conn:
                continue
            reference = atom_site[col_name].as_array()
            dtype = reference.dtype
            query = struct_conn[sc_name].as_array(dtype)
            if np.issubdtype(reference.dtype, str):
                reference[reference == "?"] = "."
                query[query == "?"] = "."
            reference_arrays.append(reference)
            query_arrays.append(query[covale_mask])
        atom_indices[i] = _find_matches(query_arrays, reference_arrays)
    first, second = atom_indices
    exists = (first != -1) & (second != -1)
    first, second = first[exists], second[exists]
    bond_order = struct_conn["pdbx_value_order"].as_array(str, "")
    bond_order = bond_order[covale_mask][exists]
    bond_types = [PDBX_BOND_ORDER_TO_TYPE[order] for order in bond_order]
    return BondList(atom_site.row_count, np.stack([first, second, bond_types], axis=-1))


def _get_model_starts(model_array: np.ndarray) -> np.ndarray:
    _, indices = np.unique(model_array, return_index=True)
    indices.sort()
    return indices


def _filter_model(atom_site: CIFCategory, model_starts: np.ndarray, model: int) -> CIFCategory:
    model_starts = np.append(model_starts, [atom_site.row_count])
    model_index = model - 1
    return _filter(atom_site, slice(model_starts[model_index], model_starts[model_index + 1]))


def _get_box(block: CIFBlock) -> np.ndarray | None:
    cell = block.get("cell")
    if cell is None:
        return None
    try:
        len_a, len_b, len_c = (float(cell[length].as_item()) for length in ["length_a", "length_b", "length_c"])
        alpha, beta, gamma = (np.deg2rad(float(cell[angle].as_item())) for angle in ["angle_alpha", "angle_beta", "angle_gamma"])
    except ValueError:
        return None
    return vectors_from_unitcell(len_a, len_b, len_c, alpha, beta, gamma)


def _apply_transformations(structure: AtomArray, transformation_dict: dict, operations: list) -> AtomArray:
    assembly_coord = np.zeros((len(operations), *structure.coord.shape))
    for i, operation in enumerate(operations):
        coord = structure.coord
        for op_step in operation:
            rotation_matrix, translation_vector = transformation_dict[op_step]
            coord = matrix_rotate(coord, rotation_matrix)
            coord += translation_vector
        assembly_coord[i] = coord
    return repeat(structure, assembly_coord)


def _get_transformations(struct_oper: CIFCategory) -> dict:
    transformation_dict = {}
    for index, id_ in enumerate(struct_oper["id"].as_array(str)):
        rotation_matrix = np.array([[struct_oper[f"matrix[{i}][{j}]"].as_array(float)[index] for j in (1, 2, 3)] for i in (1, 2, 3)])
        translation_vector = np.array([struct_oper[f"vector[{i}]"].as_array(float)[index] for i in (1, 2, 3)])
        transformation_dict[id_] = (rotation_matrix, translation_vector)
    return transformation_dict


def _parse_operation_expression(expression: str) -> list:
    steps = [e for e in expression.replace(")", "").split("(") if len(e) > 0]
    steps.reverse()
    operations = []
    for one_step_expr in steps:
        ids = []
        for expr in one_step_expr.split(","):
            if "-" in expr:
                first, last = expr.split("-")
                ids.extend([str(i) for i in range(int(first), int(last) + 1)])
            else:
                ids.append(expr)
        operations.append(ids)
    return list(itertools.product(*operations))


def _determine_entity_id(chain_id: np.ndarray) -> np.ndarray:
    entity_id = np.zeros(len(chain_id), dtype=int)
    translation: dict = {}
    next_id = 1
    for i in range(len(chain_id)):
        try:
            entity_id[i] = translation[chain_id[i]]
        except KeyError:
            translation[chain_id[i]] = next_id
            entity_id[i] = next_id
            next_id += 1
    return entity_id


def _filter_bonds(array: AtomArray, connection: str) -> np.ndarray:
    bond_array = array.bonds.as_array()
    r1, r2 = get_residue_starts_for(array, bond_array[:, :2].flatten()).reshape(-1, 2).T
    if connection == "intra":
        return bond_array[r1 == r2]
    if connection == "inter":
        return bond_array[r1 != r2]
    message = "Invalid 'connection' option"
    raise ValueError(message)


def _set_inter_residue_bonds(array: AtomArray, atom_site: CIFCategory) -> CIFCategory | None:
    columns = ["label_asym_id", "label_comp_id", "label_seq_id", "label_atom_id", "pdbx_PDB_ins_code"]
    bond_array = _filter_bonds(array, "inter")
    if len(bond_array) == 0:
        return None
    struct_conn = CIFCategory()
    struct_conn["id"] = np.arange(1, len(bond_array) + 1)
    struct_conn["conn_type_id"] = np.full(len(bond_array), "covale")
    struct_conn["pdbx_value_order"] = CIFColumn(
        np.array([PDBX_BOND_TYPE_TO_ORDER[btype] for btype in bond_array[:, 2]]),
        np.where(bond_array[:, 2] == BondType.ANY, MaskValue.MISSING, MaskValue.PRESENT),
    )
    for col_name in columns:
        annot = atom_site[col_name].as_array()
        for i in range(2):
            struct_conn[_get_struct_conn_col_name(col_name, i + 1)] = annot[bond_array[:, i]]
    return struct_conn


def _set_intra_residue_bonds(array: AtomArray, atom_site: CIFCategory) -> CIFCategory | None:
    if (array.res_name == "").any():
        message = "Structure contains atoms with empty residue name, but it is required to write intra-residue bonds"
        raise BadStructureError(message)
    if (array.atom_name == "").any():
        message = "Structure contains atoms with empty atom name, but it is required to write intra-residue bonds"
        raise BadStructureError(message)
    bond_array = _filter_bonds(array, "intra")
    if len(bond_array) == 0:
        return None
    value_order = np.zeros(len(bond_array), dtype="U4")
    aromatic_flag = np.zeros(len(bond_array), dtype="U1")
    for i, bond_type in enumerate(bond_array[:, 2]):
        if bond_type == BondType.ANY:
            continue
        order, aromatic = COMP_BOND_TYPE_TO_ORDER[bond_type]
        value_order[i] = order
        aromatic_flag[i] = aromatic
    any_mask = bond_array[:, 2] == BondType.ANY
    atom_id_1 = array.atom_name[bond_array[:, 0]]
    atom_id_2 = array.atom_name[bond_array[:, 1]]
    comp_id = array.res_name[bond_array[:, 0]]
    _, unique_indices = np.unique(np.stack([comp_id, atom_id_1, atom_id_2], axis=-1), axis=0, return_index=True)
    unique_indices.sort()
    chem_comp_bond = CIFCategory()
    n_bonds = len(unique_indices)
    chem_comp_bond["pdbx_ordinal"] = np.arange(1, n_bonds + 1, dtype=np.int32)
    chem_comp_bond["comp_id"] = comp_id[unique_indices]
    chem_comp_bond["atom_id_1"] = atom_id_1[unique_indices]
    chem_comp_bond["atom_id_2"] = atom_id_2[unique_indices]
    chem_comp_bond["value_order"] = CIFColumn(
        value_order[unique_indices], np.where(any_mask[unique_indices], MaskValue.MISSING, MaskValue.PRESENT)
    )
    chem_comp_bond["pdbx_aromatic_flag"] = CIFColumn(
        aromatic_flag[unique_indices], np.where(any_mask[unique_indices], MaskValue.MISSING, MaskValue.PRESENT)
    )
    chem_comp_bond["pdbx_stereo_config"] = CIFColumn(np.zeros(n_bonds, dtype="U1"), np.full(n_bonds, MaskValue.MISSING))
    return chem_comp_bond


def _get_or_create_block(pdbx_component: object, block_name: str | None) -> CIFBlock:
    if isinstance(pdbx_component, CIFFile):
        if block_name is None:
            block_name = next(iter(pdbx_component.keys())) if len(pdbx_component) > 0 else "structure"
        if block_name not in pdbx_component:
            pdbx_component[block_name] = CIFBlock()
        return pdbx_component[block_name]
    return pdbx_component  # type: ignore[return-value]


def set_structure(pdbx_file: object, array: AtomArray, data_block: str | None = None, include_bonds: bool = False) -> None:
    if not isinstance(array, _base.AtomArray):
        message = f"Structure must be AtomArray or AtomArrayStack, but got {type(array).__name__}"
        raise ValueError(message)
    if array.array_length() == 0:
        message = "Structure must not be empty"
        raise BadStructureError(message)
    block = _get_or_create_block(pdbx_file, data_block)
    atom_site = CIFCategory()
    atom_site["group_PDB"] = np.where(array.hetero, "HETATM", "ATOM")
    atom_site["type_symbol"] = np.copy(array.element)
    atom_site["label_atom_id"] = np.copy(array.atom_name)
    atom_site["label_alt_id"] = CIFColumn(np.full(array.array_length(), "."), np.full(array.array_length(), MaskValue.INAPPLICABLE))
    atom_site["label_comp_id"] = np.copy(array.res_name)
    atom_site["label_asym_id"] = np.copy(array.chain_id)
    atom_site["label_entity_id"] = _determine_entity_id(array.chain_id)
    atom_site["label_seq_id"] = np.copy(array.res_id)
    atom_site["pdbx_PDB_ins_code"] = CIFColumn(
        np.copy(array.ins_code), np.where(array.ins_code == "", MaskValue.INAPPLICABLE, MaskValue.PRESENT)
    )
    atom_site["auth_seq_id"] = atom_site["label_seq_id"]
    atom_site["auth_comp_id"] = atom_site["label_comp_id"]
    atom_site["auth_asym_id"] = atom_site["label_asym_id"]
    atom_site["auth_atom_id"] = atom_site["label_atom_id"]
    categories = array.get_annotation_categories()
    if "atom_id" in categories:
        atom_site["id"] = np.copy(array.atom_id)
    if "b_factor" in categories:
        atom_site["B_iso_or_equiv"] = np.copy(array.b_factor)
    if "occupancy" in categories:
        atom_site["occupancy"] = np.copy(array.occupancy)
    if "charge" in categories:
        atom_site["pdbx_formal_charge"] = CIFColumn(
            np.array([f"{c:+d}" if c != 0 else "?" for c in array.charge]),
            np.where(array.charge == 0, MaskValue.MISSING, MaskValue.PRESENT),
        )
    if array.bonds is not None:
        struct_conn = _set_inter_residue_bonds(array, atom_site)
        if struct_conn is not None:
            block["struct_conn"] = struct_conn
        if include_bonds:
            chem_comp_bond = _set_intra_residue_bonds(array, atom_site)
            if chem_comp_bond is not None:
                block["chem_comp_bond"] = chem_comp_bond
    atom_site["Cartn_x"] = np.copy(np.ravel(array.coord[..., 0]))
    atom_site["Cartn_y"] = np.copy(np.ravel(array.coord[..., 1]))
    atom_site["Cartn_z"] = np.copy(np.ravel(array.coord[..., 2]))
    atom_site["pdbx_PDB_model_num"] = np.ones(array.array_length(), dtype=np.int32)
    if "atom_id" not in categories:
        atom_site["id"] = np.arange(1, len(atom_site["group_PDB"]) + 1)
    block["atom_site"] = atom_site
    if array.box is not None:
        box = array.box[0] if array.box.ndim == 3 else array.box
        len_a, len_b, len_c, alpha, beta, gamma = unitcell_from_vectors(box)
        cell = CIFCategory()
        cell["length_a"] = len_a
        cell["length_b"] = len_b
        cell["length_c"] = len_c
        cell["angle_alpha"] = np.rad2deg(alpha)
        cell["angle_beta"] = np.rad2deg(beta)
        cell["angle_gamma"] = np.rad2deg(gamma)
        block["cell"] = cell


def _get_block(pdbx_component: object, block_name: str | None) -> object:
    if not isinstance(pdbx_component, CIFBlock):
        if block_name is None:
            return pdbx_component.block  # type: ignore[attr-defined]
        return pdbx_component[block_name]  # type: ignore[index]
    return pdbx_component


def get_component(pdbx_file: object, data_block: str | None = None, use_ideal_coord: bool = True, res_name: str | None = None) -> AtomArray:
    import warnings  # noqa: PLC0415

    block = _get_block(pdbx_file, data_block)
    try:
        atom_category = block["chem_comp_atom"]
    except KeyError:
        message = "Missing 'chem_comp_atom' category in file"
        raise InvalidFileError(message) from None
    if res_name is not None:
        atom_category = _filter(atom_category, atom_category["comp_id"].as_array() == res_name)
        if atom_category.row_count == 0:
            message = f"No rows with residue name '{res_name}' found in 'chem_comp_atom' category"
            raise KeyError(message)
    array = AtomArray(atom_category.row_count)
    array.set_annotation("hetero", np.full(len(atom_category["comp_id"]), True))
    array.set_annotation("res_name", atom_category["comp_id"].as_array(str))
    array.set_annotation("atom_name", atom_category["atom_id"].as_array(str))
    array.set_annotation("element", atom_category["type_symbol"].as_array(str))
    array.set_annotation("charge", atom_category["charge"].as_array(int, 0))
    coord_fields = [f"pdbx_model_Cartn_{dim}_ideal" for dim in ("x", "y", "z")]
    alt_coord_fields = [f"model_Cartn_{dim}" for dim in ("x", "y", "z")]
    if not use_ideal_coord:
        coord_fields, alt_coord_fields = alt_coord_fields, coord_fields
    try:
        for i, field in enumerate(coord_fields):
            array.coord[:, i] = atom_category[field].as_array(np.float32)
    except KeyError as err:
        warnings.warn(
            f"Attribute '{err.args[0]}' not found within 'chem_comp_atom' category. The fallback coordinates will be used instead",
            UserWarning,
            stacklevel=2,
        )
        for i, field in enumerate(alt_coord_fields):
            array.coord[:, i] = atom_category[field].as_array(np.float32)
    try:
        bond_category = block["chem_comp_bond"]
        if res_name is not None:
            bond_category = _filter(bond_category, bond_category["comp_id"].as_array() == res_name)
    except KeyError:
        warnings.warn("Category 'chem_comp_bond' not found. No bonds will be parsed", UserWarning, stacklevel=2)
    else:
        bonds = BondList(array.array_length())
        for atom1, atom2, order, aromatic_flag in zip(
            bond_category["atom_id_1"].as_array(str),
            bond_category["atom_id_2"].as_array(str),
            bond_category["value_order"].as_array(str),
            bond_category["pdbx_aromatic_flag"].as_array(str),
            strict=True,
        ):
            atom_i = np.where(array.atom_name == atom1)[0][0]
            atom_j = np.where(array.atom_name == atom2)[0][0]
            bonds.add_bond(atom_i, atom_j, COMP_BOND_ORDER_TO_TYPE[order, aromatic_flag])
        array.bonds = bonds
    return array


# ---------------------------------------------------------------------------------------------
# 4. CCD-backed bonds (biotite.structure.info) and connect_via_residue_names
# ---------------------------------------------------------------------------------------------

_BOND_TYPES = {
    ("SING", "N"): BondType.SINGLE,
    ("DOUB", "N"): BondType.DOUBLE,
    ("TRIP", "N"): BondType.TRIPLE,
    ("QUAD", "N"): BondType.QUADRUPLE,
    ("SING", "Y"): BondType.AROMATIC_SINGLE,
    ("DOUB", "Y"): BondType.AROMATIC_DOUBLE,
    ("TRIP", "Y"): BondType.AROMATIC_TRIPLE,
}
_CCD: dict[str, object] = {"index": None, "path": None}
_INTRA_BONDS: dict[str, dict] = {}


def set_ccd(source: object) -> None:
    """The Chemical Component Dictionary ``bonds_in_residue`` / ``link_type`` read: a path to ``components.cif``
    or a ``foldjet.structure.ccd.CcdIndex``."""
    _INTRA_BONDS.clear()
    if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        _CCD["path"], _CCD["index"] = str(source), None
    else:
        _CCD["path"], _CCD["index"] = None, source


def _ccd_index() -> object:
    if _CCD["index"] is None:
        if _CCD["path"] is None:
            message = (
                "px_compat: no Chemical Component Dictionary is set (the reference package bundles one); "
                "call foldjet.structure.px_compat.set_ccd(<components.cif>) or install(ccd=...)"
            )
            raise RuntimeError(message)
        from foldjet.structure.ccd import CcdIndex  # noqa: PLC0415

        _CCD["index"] = CcdIndex(_CCD["path"])
    return _CCD["index"]


def bonds_in_residue(res_name: str) -> dict:
    """``{(atom_name_1, atom_name_2): bond type}`` of a residue, in the file's order (``{}`` for unknown residues)."""
    if res_name not in _INTRA_BONDS:
        index = _ccd_index()
        out: dict = {}
        if res_name in index and "chem_comp_bond" in (block := index.block(res_name)):
            c = "chem_comp_bond"
            for a1, a2, order, flag in zip(
                _native_strings(block, c, "atom_id_1").tolist(),
                _native_strings(block, c, "atom_id_2").tolist(),
                _native_strings(block, c, "value_order").tolist(),
                _native_strings(block, c, "pdbx_aromatic_flag").tolist(),
                strict=True,
            ):
                out[a1, a2] = _BOND_TYPES[order, flag]
        _INTRA_BONDS[res_name] = out
    return _INTRA_BONDS[res_name]


def bond_type(res_name: str, atom_name1: str, atom_name2: str) -> BondType | None:
    bonds = bonds_in_residue(res_name)
    kind = bonds.get((atom_name1, atom_name2))
    if kind is None:
        kind = bonds.get((atom_name2, atom_name1))
    return None if kind is None else BondType(kind)


def link_type(res_name: str) -> str | None:
    index = _ccd_index()
    code = res_name.upper()
    if code not in index:
        return None
    return str(index.chem_comp(code, "type"))


_PEPTIDE_LINKS = ["PEPTIDE LINKING", "L-PEPTIDE LINKING", "D-PEPTIDE LINKING"]
_NUCLEIC_LINKS = ["RNA LINKING", "DNA LINKING"]


def _connect_inter_residue(atoms: AtomArray, residue_starts: np.ndarray) -> BondList:
    bonds = []
    atom_names, res_names, res_ids, chain_ids = atoms.atom_name, atoms.res_name, atoms.res_id, atoms.chain_id
    for i in range(len(residue_starts) - 2):
        curr, nxt, after = residue_starts[i], residue_starts[i + 1], residue_starts[i + 2]
        if chain_ids[nxt] != chain_ids[curr]:
            continue
        if res_ids[nxt] - res_ids[curr] > 1:
            continue
        curr_link, next_link = link_type(res_names[curr]), link_type(res_names[nxt])
        if curr_link in _PEPTIDE_LINKS and next_link in _PEPTIDE_LINKS:
            c_name, n_name = "C", "N"
        elif curr_link in _NUCLEIC_LINKS and next_link in _NUCLEIC_LINKS:
            c_name, n_name = "O3'", "P"
        else:
            continue
        ci = curr + np.where(atom_names[curr:nxt] == c_name)[0]
        ni = nxt + np.where(atom_names[nxt:after] == n_name)[0]
        if len(ci) == 0 or len(ni) == 0:
            continue
        bonds.append((ci[0], ni[0], BondType.SINGLE))
    return BondList(atoms.array_length(), np.array(bonds, dtype=np.uint32))


def connect_via_residue_names(atoms: AtomArray, inter_residue: bool = True, custom_bond_dict: dict | None = None) -> BondList:
    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    atom_names, res_names = atoms.atom_name, atoms.res_name
    rows: list[tuple[int, int, int]] = []
    for r in range(len(starts) - 1):
        a, b = int(starts[r]), int(starts[r + 1])
        res = res_names[a]
        table = bonds_in_residue(res) if custom_bond_dict is None else custom_bond_dict.get(res, {})
        if not table:
            continue
        where: dict[str, list[int]] = {}
        for k, name in enumerate(atom_names[a:b].tolist()):
            where.setdefault(name, []).append(a + k)
        for (n1, n2), kind in table.items():
            i1, i2 = where.get(n1), where.get(n2)
            if i1 and i2:
                rows.extend((i, j, kind) for i in i1 for j in i2)
    bond_list = BondList(atoms.array_length(), np.array(rows))
    if inter_residue:
        return bond_list.merge(_connect_inter_residue(atoms, starts))
    return bond_list


# ---------------------------------------------------------------------------------------------
# CellList: geometry kernels belong to ``structure/geom.py`` (the fjstruct_geom.cpp owner); this adapter
# uses it when it exists and otherwise a plain chunked float32 search.  TEMPORARY: remove the fallback
# once geom.py has landed on this branch.
# ---------------------------------------------------------------------------------------------


class CellList:
    """``biotite.structure.CellList`` for the non-periodic case: atoms within a radius of query points."""

    def __init__(self, atom_array: object, cell_size: float, periodic: bool = False, box: np.ndarray | None = None, selection: np.ndarray | None = None) -> None:
        coord = getattr(atom_array, "coord", atom_array)
        coord = np.asarray(coord, np.float32)
        if periodic:
            message = "px_compat.CellList: periodic cell lists are not implemented"
            raise NotImplementedError(message)
        self._geom = None
        try:
            from foldjet.structure import geom  # type: ignore[attr-defined]  # noqa: PLC0415

            self._geom = geom.CellList(atom_array, cell_size, periodic, box, selection)
        except ImportError:  # TEMPORARY adapter, see the section comment
            self._coord = coord
            self._selection = np.ones(len(coord), bool) if selection is None else np.asarray(selection, bool)
            self._ids = np.flatnonzero(self._selection)
            self._pts = coord[self._ids]

    def get_atoms(self, coord: np.ndarray, radius: float | np.ndarray, as_mask: bool = False) -> np.ndarray:
        if self._geom is not None:
            return self._geom.get_atoms(coord, radius, as_mask)
        coord = np.asarray(coord, np.float32)
        single = coord.ndim == 1
        q = coord.reshape(-1, 3)
        radii = np.broadcast_to(np.asarray(radius, np.float32), (len(q),)).astype(np.float32)
        sq_r = radii * radii
        n_total = len(self._coord)
        hits = []
        step = max(1, 4_000_000 // max(1, len(self._pts)))
        for a in range(0, len(q), step):
            d = q[a : a + step, None, :] - self._pts[None, :, :]
            sq = d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2]
            ok = sq <= sq_r[a : a + step, None]
            hits.extend(self._ids[row] for row in ok)
        if as_mask:
            out = np.zeros((len(q), n_total), bool)
            for i, h in enumerate(hits):
                out[i, h] = True
            return out[0] if single else out
        width = max((len(h) for h in hits), default=0)
        out = np.full((len(q), width), -1, np.int32)
        for i, h in enumerate(hits):
            out[i, : len(h)] = h
        return out[0] if single else out


# ---------------------------------------------------------------------------------------------
# 5. the biotite.* module tree and install()
# ---------------------------------------------------------------------------------------------


class _StubMeta(type):
    def __call__(cls, *args: object, **kwargs: object) -> object:
        message = (
            f"'{cls._where}' is not implemented by foldjet's px_compat (it stands in for the biotite name PXDesign "
            f"imports but does not use); implement it there with an equality test against biotite before relying on it"
        )
        raise NotImplementedError(message)


def _stub(qualified: str) -> type:
    return _StubMeta(qualified.rsplit(".", 1)[-1], (), {"_where": qualified})


class _Module(types.ModuleType):
    """A package of the ``biotite.*`` tree: the implemented names, and a stub for any other public name."""

    def __getattr__(self, name: str) -> object:
        if name.startswith("_"):
            raise AttributeError(name)
        stub = _stub(f"{self.__name__}.{name}")
        self.__dict__[name] = stub
        return stub


def _module(name: str, names: dict, *, package: bool) -> _Module:
    module = _Module(name)
    if package:
        module.__path__ = []  # type: ignore[attr-defined]
    module.__dict__.update(names)
    module.__dict__["__px_compat__"] = True
    return module


class PDBFile:
    """``biotite.structure.io.pdb.PDBFile`` (read + ``get_structure``): see ``_pdb_get_structure``."""

    def __init__(self, lines: list[str] | None = None) -> None:
        self.lines = lines or []

    @classmethod
    def read(cls, file: object) -> PDBFile:
        if isinstance(file, (str, bytes)) or hasattr(file, "__fspath__"):
            with open(file) as handle:  # noqa: PTH123
                return cls(handle.read().splitlines())
        return cls(file.read().splitlines())

    def get_structure(self, *args: object, **kwargs: object) -> AtomArray:
        return _pdb_get_structure(self, *args, **kwargs)


def _pdb_get_structure(pdb: PDBFile, model: int | None = None, altloc: str = "first", extra_fields: list | None = None, include_bonds: bool = False) -> AtomArray:
    message = "px_compat: PDBFile.get_structure is not implemented yet (the PDB-input path of PXDesign)"
    raise NotImplementedError(message)


def _modules() -> dict[str, _Module]:
    struct_names = {
        "AtomArray": AtomArray,
        "Atom": Atom,
        "BondList": BondList,
        "BondType": BondType,
        "CellList": CellList,
        "get_residue_starts": get_residue_starts,
        "get_chain_starts": get_chain_starts,
        "get_residues": get_residues,
        "residue_iter": residue_iter,
        "segment_iter": segment_iter,
        "apply_segment_wise": apply_segment_wise,
        "spread_segment_wise": spread_segment_wise,
        "apply_residue_wise": apply_residue_wise,
        "spread_residue_wise": spread_residue_wise,
        "find_connected": find_connected,
        "get_molecule_indices": get_molecule_indices,
        "connect_via_residue_names": connect_via_residue_names,
        "repeat": repeat,
        "vectors_from_unitcell": vectors_from_unitcell,
        "unitcell_from_vectors": unitcell_from_vectors,
        "BadStructureError": BadStructureError,
    }
    convert_names = {
        "PDBX_COVALENT_TYPES": PDBX_COVALENT_TYPES,
        "PDBX_BOND_ORDER_TO_TYPE": PDBX_BOND_ORDER_TO_TYPE,
        "PDBX_BOND_TYPE_TO_ORDER": PDBX_BOND_TYPE_TO_ORDER,
        "COMP_BOND_ORDER_TO_TYPE": COMP_BOND_ORDER_TO_TYPE,
        "COMP_BOND_TYPE_TO_ORDER": COMP_BOND_TYPE_TO_ORDER,
        **{
            n: globals()[n]
            for n in (
                "_filter",
                "_get_or_fallback",
                "_fill_annotations",
                "_parse_inter_residue_bonds",
                "_find_matches",
                "_get_struct_conn_col_name",
                "_get_model_starts",
                "_filter_model",
                "_get_box",
                "_apply_transformations",
                "_get_transformations",
                "_parse_operation_expression",
                "_determine_entity_id",
                "set_structure",
                "get_component",
            )
        },
    }
    pdbx_names = {
        "CIFFile": CIFFile,
        "CIFBlock": CIFBlock,
        "CIFCategory": CIFCategory,
        "CIFColumn": CIFColumn,
        "CIFData": CIFData,
        "MaskValue": MaskValue,
        "set_structure": set_structure,
        "get_component": get_component,
    }
    root = _module("biotite", {"InvalidFileError": InvalidFileError}, package=True)
    st = _module("biotite.structure", struct_names, package=True)
    mods = {
        "biotite": root,
        "biotite.structure": st,
        "biotite.structure.atoms": _module("biotite.structure.atoms", {"AtomArray": AtomArray, "Atom": Atom, "repeat": repeat}, package=False),
        "biotite.structure.molecules": _module("biotite.structure.molecules", {"get_molecule_indices": get_molecule_indices}, package=False),
        "biotite.structure.bonds": _module("biotite.structure.bonds", {"BondList": BondList, "BondType": BondType, "find_connected": find_connected}, package=False),
        "biotite.structure.residues": _module("biotite.structure.residues", {"get_residue_starts": get_residue_starts, "get_residues": get_residues, "residue_iter": residue_iter}, package=False),
        "biotite.structure.chains": _module("biotite.structure.chains", {"get_chain_starts": get_chain_starts}, package=False),
        "biotite.structure.info": _module("biotite.structure.info", {"bonds_in_residue": bonds_in_residue, "bond_type": bond_type, "link_type": link_type}, package=False),
        "biotite.structure.io": _module("biotite.structure.io", {}, package=True),
        "biotite.structure.io.pdb": _module("biotite.structure.io.pdb", {"PDBFile": PDBFile}, package=False),
        "biotite.structure.io.pdbx": _module("biotite.structure.io.pdbx", pdbx_names, package=True),
        "biotite.structure.io.pdbx.convert": _module("biotite.structure.io.pdbx.convert", convert_names, package=False),
        "biotite.structure.io.pdbx.cif": _module("biotite.structure.io.pdbx.cif", {k: pdbx_names[k] for k in ("CIFFile", "CIFBlock", "CIFCategory", "CIFColumn", "CIFData")}, package=False),
    }
    for name, module in mods.items():
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(mods[parent], child, module)
    mods["biotite.structure.io.pdbx"].convert = mods["biotite.structure.io.pdbx.convert"]
    return mods


_HELD: list[dict] = []


def installed(ccd: object = None):  # noqa: ANN201
    """Context manager: the ``biotite.*`` names resolve to this module's objects inside the block."""
    import contextlib  # noqa: PLC0415

    @contextlib.contextmanager
    def manager() -> Iterator[None]:
        uninstall = install(ccd)
        try:
            yield
        finally:
            uninstall()

    return manager()


def install(ccd: object = None) -> Callable[[], None]:
    """Register the ``biotite.*`` module objects in ``sys.modules``; returns the function that puts back what was there.

    ``ccd``: path of the Chemical Component Dictionary (``components.cif``) or a ``CcdIndex`` that
    ``bonds_in_residue`` / ``link_type`` read (see :func:`set_ccd`).  Must run before the first import of an
    upstream module that imports ``biotite``; if the real package is already imported in this process it is
    an error rather than a silent mix of two ``AtomArray`` classes.
    """
    real = sys.modules.get("biotite")
    if real is not None and not getattr(real, "__px_compat__", False) and not getattr(real, "__fj_native__", False):
        message = "px_compat.install(): the real 'biotite' is already imported in this process"
        raise RuntimeError(message)
    if ccd is not None:
        set_ccd(ccd)
    mods = _modules()
    before = {name: sys.modules.get(name) for name in mods}
    sys.modules.update(mods)

    def uninstall() -> None:
        for name, old in before.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old

    return uninstall
