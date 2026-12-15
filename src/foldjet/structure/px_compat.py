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
        else:
            self._bonds = np.zeros((0, 3), np.uint32)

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

    def _max_bonds_per_atom(self) -> int:
        if len(self._bonds) == 0:
            return 0
        return int(np.bincount(self._bonds[:, :2].reshape(-1), minlength=self._atom_count).max())

    # -- API
    def copy(self) -> BondList:
        out = BondList(self._atom_count)
        out._bonds = self._bonds.copy()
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
        width = self._max_bonds_per_atom()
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


