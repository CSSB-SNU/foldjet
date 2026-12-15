"""Native geometry kernels: cell lists, neighbour search, SASA, hydrogen bonds, token-wise copy.

C++ in ``_native/fjstruct_geom.cpp`` (built by ``_native/build_geom.sh`` into
``libfjgeom_<arch>.so``), called through ``ctypes``.  Semantics follow the documented behaviour
of ``biotite.structure`` (``CellList``, ``sasa``, ``hbond``) and ``sklearn.neighbors.KDTree``;
no reference library is imported here.  Every entry takes ``threads`` (default: the CPUs this
process may use, at most 8).
"""

from __future__ import annotations

import ctypes as C
import os
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np

from foldjet.structure._lib import NativeLibraryMissingError, _flags

__all__ = [
    "CellList",
    "KDTree",
    "distance",
    "distance_sq",
]

_DIR = Path(__file__).parent / "_native"
_MAX_THREADS = 8


def default_threads() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(_MAX_THREADS, n))


@lru_cache(maxsize=1)
def _lib() -> C.CDLL:
    names = []
    flags = _flags()
    if {"avx2", "bmi2", "fma", "movbe"} <= flags:
        names.append("libfjgeom_x86-64-v3.so")
    names.append("libfjgeom_x86-64.so")
    errors = []
    for name in names:
        path = _DIR / name
        if not path.exists():
            errors.append(f"{name}: not built")
            continue
        try:
            dll = C.CDLL(str(path))
        except OSError as exc:
            errors.append(f"{name}: {exc}")
            continue
        _prototypes(dll)
        return dll
    message = "no usable native geometry library in " + str(_DIR) + ": " + "; ".join(errors)
    raise NativeLibraryMissingError(message)


def _prototypes(d: C.CDLL) -> None:
    vp, i64, i32, f32, f64, ci = C.c_void_p, C.c_int64, C.c_int32, C.c_float, C.c_double, C.c_int
    sig = {
        "fjg_cl_new_f32": (vp, [vp, i64, f32, vp, i64, vp, vp]),
        "fjg_cl_new_f64": (vp, [vp, i64, f64, vp, i64, vp]),
        "fjg_cl_free_f32": (None, [vp]),
        "fjg_cl_free_f64": (None, [vp]),
        "fjg_cl_info_f32": (None, [vp, vp]),
        "fjg_cl_info_f64": (None, [vp, vp]),
        "fjg_cl_count_f32": (None, [vp, vp, i64, vp, f32, vp, ci, vp, ci]),
        "fjg_cl_fill_f32": (None, [vp, vp, i64, vp, f32, vp, ci, vp, vp, i64, ci]),
        "fjg_cl_mask_f32": (None, [vp, vp, i64, vp, f32, vp, ci, vp, i64, ci]),
        "fjg_cl_count_f64": (None, [vp, vp, i64, vp, f64, vp, ci, vp, ci]),
        "fjg_cl_fill_f64": (None, [vp, vp, i64, vp, f64, vp, ci, vp, vp, i64, ci]),
        "fjg_knn_f64": (ci, [vp, i64, vp, i64, ci, f64, vp, vp, ci]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(d, name)
        fn.restype = res
        fn.argtypes = args


def _p(a: np.ndarray | None) -> int | None:
    return None if a is None else a.ctypes.data


# ------------------------------------------------------------------------------------------
# distance helpers
# ------------------------------------------------------------------------------------------
def _coord_of(x: object) -> np.ndarray:
    return np.asarray(getattr(x, "coord", x))


def _displacement(a: np.ndarray, b: np.ndarray, box: np.ndarray | None) -> np.ndarray:
    diff = b - a
    if box is None:
        return diff
    box = np.asarray(box)
    frac = (diff @ np.linalg.inv(box)) % 1
    orth = _is_orthogonal(box)
    if orth:
        frac = np.where(frac > 0.5, frac - 1, frac)
        return (frac @ box).astype(diff.dtype)
    base = frac @ box
    shifts = np.array([i * box[0] + j * box[1] + k * box[2] for i in (-1, 0) for j in (-1, 0) for k in (-1, 0)])
    cand = base[..., None, :] + shifts
    best = np.argmin((cand * cand).sum(-1), axis=-1)
    return np.take_along_axis(cand, best[..., None, None], axis=-2)[..., 0, :].astype(diff.dtype)


def _is_orthogonal(box: np.ndarray) -> bool:
    d = box @ box.T
    return bool(np.all(np.abs(d[np.triu_indices(3, 1)]) < 1e-6))


def distance(a: object, b: object, box: np.ndarray | None = None) -> np.ndarray:
    """Euclidean distance between coordinates (optionally under the minimum-image convention)."""
    d = _displacement(_coord_of(a), _coord_of(b), box)
    return np.sqrt((d * d).sum(axis=-1))


def distance_sq(a: object, b: object, box: np.ndarray | None = None) -> np.ndarray:
    """Squared distance, same inputs as :func:`distance`."""
    d = _displacement(_coord_of(a), _coord_of(b), box)
    return (d * d).sum(axis=-1)


# ------------------------------------------------------------------------------------------
# cell list
# ------------------------------------------------------------------------------------------
class CellList:
    """Atoms binned into cubic cells of edge ``cell_size``; radius and cell-block queries.

    Same call surface and result order as ``biotite.structure.CellList`` (``get_atoms``,
    ``get_atoms_in_cells``, ``create_adjacency_matrix``); ``get_atoms_csr`` returns the sparse
    form (``offsets``, ``indices``) without the ``-1`` padding.
    """

    def __init__(
        self,
        atom_array: object,
        cell_size: float,
        periodic: bool = False,
        box: np.ndarray | None = None,
        selection: np.ndarray | None = None,
        *,
        threads: int | None = None,
    ) -> None:
        coord = np.ascontiguousarray(_coord_of(atom_array), np.float32)
        if coord.ndim != 2 or coord.shape[1] != 3:
            message = "Coordinates must have shape (n,3)"
            raise ValueError(message)
        if selection is None:
            check = coord
        else:
            selection = np.asarray(selection, bool)
            if selection.shape[0] != coord.shape[0]:
                message = f"Atom array has length {coord.shape[0]}, but selection has length {selection.shape[0]}"
                raise IndexError(message)
            check = coord[selection]
        if check.shape[0] == 0:
            message = "Coordinates must not be empty"
            raise ValueError(message)
        if not np.isfinite(check).all():
            message = "Coordinates contain non-finite values"
            raise ValueError(message)
        if cell_size <= 0:
            message = "Cell size must be greater than 0"
            raise ValueError(message)
        box9 = None
        self._box = None
        if periodic:
            b = box if box is not None else getattr(atom_array, "box", None)
            if b is None:
                message = "AtomArray must have a box to enable periodicity"
                raise ValueError(message)
            b = np.asarray(b)
            if b.shape != (3, 3):
                message = "Box has invalid shape"
                raise ValueError(message)
            if np.isnan(b).any():
                message = "Box contains NaN values"
                raise ValueError(message)
            self._box = b
            box9 = np.ascontiguousarray(b, np.float32)
        self._coord = coord
        self._periodic = bool(periodic)
        self._cell_size = np.float32(cell_size)
        self._n = coord.shape[0]
        self._threads = threads or default_threads()
        sel8 = None if selection is None else np.ascontiguousarray(selection, np.uint8)
        err = C.c_int(0)
        self._h = _lib().fjg_cl_new_f32(
            _p(coord), self._n, float(self._cell_size), _p(sel8), self._n, _p(box9), C.byref(err)
        )
        if not self._h:
            message = f"cell list construction failed (code {err.value}: 2 = grid too large, 3 = singular box)"
            raise ValueError(message)
        self._sel = sel8

    def __del__(self) -> None:
        h = getattr(self, "_h", None)
        if h:
            _lib().fjg_cl_free_f32(h)
            self._h = None

    # -- helpers
    def _prep(self, coord: np.ndarray, radius: object, radius_dtype: type) -> tuple:
        coord = np.asarray(coord)
        if coord.ndim == 1 and coord.shape[0] == 3:
            q = np.ascontiguousarray(coord[None, :], np.float32)
            multi_coord = False
        elif coord.ndim == 2 and coord.shape[1] == 3:
            q = np.ascontiguousarray(coord, np.float32)
            multi_coord = True
        else:
            message = "Invalid shape for input coordinates"
            raise ValueError(message)
        if isinstance(radius, np.ndarray):
            if not multi_coord:
                message = "Cannot accept array of radii, if a single position is given"
                raise ValueError(message)
            if radius.ndim != 1:
                message = "Array of radii must be one-dimensional"
                raise ValueError(message)
            if radius.shape[0] != q.shape[0]:
                message = f"Amount of radii ({radius.shape[0]}) and coordinates ({q.shape[0]}) are not equal"
                raise ValueError(message)
            if (radius < 0).any():
                message = "Radii must be a positive values"
                raise ValueError(message)
            r = np.ascontiguousarray(radius, radius_dtype)
            return q, r, True, multi_coord
        if radius < 0:
            message = "Radius must be a positive value"
            raise ValueError(message)
        return q, np.full(1, radius, radius_dtype), False, multi_coord

    def _run(self, q, radius, multi_radius, mode, cell_r, as_mask, multi_coord):
        lib = _lib()
        m = q.shape[0]
        nt = self._threads
        rad = np.ascontiguousarray(radius, np.float32) if mode == 0 else np.zeros(1, np.float32)
        if mode == 0:
            r_ptr = _p(rad) if multi_radius else None
            r0 = float(rad[0])
            cell_r = np.ceil(rad / self._cell_size).astype(np.int32) if multi_radius else np.full(m, int(np.ceil(rad[0] / self._cell_size)), np.int32)
        else:
            r_ptr, r0 = None, 0.0
        cell_r = np.ascontiguousarray(cell_r, np.int32)
        if as_mask:
            mask = np.zeros((m, self._n), np.uint8)
            lib.fjg_cl_mask_f32(self._h, _p(q), m, r_ptr, r0, _p(cell_r), mode, _p(mask), self._n, nt)
            out = mask.view(bool)
            return out if multi_coord else out[0]
        counts = np.zeros(m, np.int64)
        lib.fjg_cl_count_f32(self._h, _p(q), m, r_ptr, r0, _p(cell_r), mode, _p(counts), nt)
        width = int(counts.max()) if m else 0
        out = np.full((m, width), -1, np.int32)
        if width:
            lib.fjg_cl_fill_f32(self._h, _p(q), m, r_ptr, r0, _p(cell_r), mode, None, _p(out), width, nt)
        return out if multi_coord else out[0]

    # -- API
    def get_atoms(self, coord: np.ndarray, radius: float | np.ndarray, as_mask: bool = False) -> np.ndarray:
        """Indices (or boolean mask) of the atoms within ``radius`` of ``coord``."""
        if len(coord) == 0:
            return np.array([], dtype=bool if as_mask else np.int32)
        q, r, multi_r, multi_c = self._prep(coord, radius, np.float32)
        return self._run(q, r, multi_r, 0, None, as_mask, multi_c)

    def get_atoms_in_cells(self, coord: np.ndarray, cell_radius: int | np.ndarray = 1, as_mask: bool = False) -> np.ndarray:
        """Atoms in the cells within ``cell_radius`` cells of ``coord``."""
        if len(coord) == 0:
            return np.array([], dtype=bool if as_mask else np.int32)
        q, r, multi_r, multi_c = self._prep(coord, cell_radius, np.int32)
        cell_r = r if multi_r else np.full(q.shape[0], int(r[0]), np.int32)
        return self._run(q, r, multi_r, 1, cell_r, as_mask, multi_c)

    def create_adjacency_matrix(self, threshold_distance: float) -> np.ndarray:
        """Boolean ``[n, n]`` matrix of atom pairs within the threshold distance."""
        if threshold_distance < 0:
            message = "Threshold must be a positive value"
            raise ValueError(message)
        if self._sel is not None:
            sel = self._sel.astype(bool)
            matrix = np.zeros((self._n, self._n), bool)
            matrix[sel, :] = self.get_atoms(self._coord[sel], threshold_distance, as_mask=True)
            return matrix
        return self.get_atoms(self._coord, threshold_distance, as_mask=True)

    def get_atoms_csr(self, coord: np.ndarray, radius: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sparse radius query: ``offsets[m+1]`` and ``indices`` (row ``i`` = ``indices[offsets[i]:offsets[i+1]]``)."""
        q, r, multi_r, _ = self._prep(np.atleast_2d(coord), radius, np.float32)
        m = q.shape[0]
        lib = _lib()
        rad = np.ascontiguousarray(r, np.float32)
        r_ptr = _p(rad) if multi_r else None
        r0 = float(rad[0])
        cell_r = np.ceil(rad / self._cell_size).astype(np.int32) if multi_r else np.full(m, int(np.ceil(rad[0] / self._cell_size)), np.int32)
        counts = np.zeros(m, np.int64)
        lib.fjg_cl_count_f32(self._h, _p(q), m, r_ptr, r0, _p(cell_r), 0, _p(counts), self._threads)
        offsets = np.zeros(m + 1, np.int64)
        np.cumsum(counts, out=offsets[1:])
        out = np.empty(int(offsets[-1]), np.int32)
        if len(out):
            lib.fjg_cl_fill_f32(self._h, _p(q), m, r_ptr, r0, _p(cell_r), 0, _p(offsets), _p(out), 0, self._threads)
        return offsets, out


# ------------------------------------------------------------------------------------------
# KDTree equivalents (float64, as sklearn)
# ------------------------------------------------------------------------------------------
class KDTree:
    """``sklearn.neighbors.KDTree`` subset: Euclidean ``query_radius`` and ``query`` (kNN).

    A uniform grid in float64 (the same arithmetic as sklearn's reduced distance), not a tree.
    ``query_radius(X, r)`` returns one index array per row, in grid order (sklearn's order is
    unspecified unless ``sort_results``); ``return_distance=True`` adds the distances.
    """

    def __init__(self, data: np.ndarray, metric: str = "euclidean", *, threads: int | None = None) -> None:
        if metric != "euclidean":
            message = "only the euclidean metric is implemented"
            raise ValueError(message)
        data = np.ascontiguousarray(data, np.float64)
        if data.ndim != 2 or data.shape[1] != 3:
            message = "data must have shape (n, 3)"
            raise ValueError(message)
        self._data = data
        self._threads = threads or default_threads()
        self._grids: dict[float, int] = {}

    def __len__(self) -> int:
        return self._data.shape[0]

    def _grid(self, cell: float) -> int:
        h = self._grids.get(cell)
        if h is None:
            err = C.c_int(0)
            h = _lib().fjg_cl_new_f64(_p(self._data), len(self._data), cell, None, len(self._data), C.byref(err))
            if not h:
                message = f"grid construction failed (code {err.value})"
                raise ValueError(message)
            self._grids[cell] = h
        return h

    def __del__(self) -> None:
        for h in getattr(self, "_grids", {}).values():
            _lib().fjg_cl_free_f64(h)
        self._grids = {}

    def query_radius(self, x: np.ndarray, r: float | np.ndarray, return_distance: bool = False, *, sort_results: bool = False):
        x = np.ascontiguousarray(x, np.float64)
        if x.ndim == 1:
            x = x[None, :]
        m = x.shape[0]
        radii = np.broadcast_to(np.asarray(r, np.float64), (m,)).copy()
        if (radii < 0).any():
            message = "Radii must be a positive values"
            raise ValueError(message)
        rmax = float(radii.max()) if m else 0.0
        cell = rmax if rmax > 0 else 1.0
        h = self._grid(cell)
        cell_r = np.ceil(radii / cell).astype(np.int32)
        counts = np.zeros(m, np.int64)
        lib = _lib()
        lib.fjg_cl_count_f64(h, _p(x), m, _p(radii), 0.0, _p(cell_r), 0, _p(counts), self._threads)
        offsets = np.zeros(m + 1, np.int64)
        np.cumsum(counts, out=offsets[1:])
        flat = np.empty(int(offsets[-1]), np.int32)
        if len(flat):
            lib.fjg_cl_fill_f64(h, _p(x), m, _p(radii), 0.0, _p(cell_r), 0, _p(offsets), _p(flat), 0, self._threads)
        rows = [flat[offsets[i] : offsets[i + 1]].astype(np.intp) for i in range(m)]
        if return_distance or sort_results:
            dists = [np.sqrt(((self._data[rows[i]] - x[i]) ** 2).sum(axis=1)) for i in range(m)]
            if sort_results:
                order = [np.argsort(d, kind="stable") for d in dists]
                rows = [a[o] for a, o in zip(rows, order, strict=True)]
                dists = [d[o] for d, o in zip(dists, order, strict=True)]
            if return_distance:
                return rows, dists
        return rows

    def query_radius_csr(self, x: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
        """Sparse form of :meth:`query_radius` for one radius: ``(offsets, indices)``."""
        x = np.ascontiguousarray(x, np.float64)
        m = x.shape[0]
        cell = float(r) if r > 0 else 1.0
        h = self._grid(cell)
        cell_r = np.full(m, 1, np.int32)
        counts = np.zeros(m, np.int64)
        lib = _lib()
        lib.fjg_cl_count_f64(h, _p(x), m, None, float(r), _p(cell_r), 0, _p(counts), self._threads)
        offsets = np.zeros(m + 1, np.int64)
        np.cumsum(counts, out=offsets[1:])
        flat = np.empty(int(offsets[-1]), np.int32)
        if len(flat):
            lib.fjg_cl_fill_f64(h, _p(x), m, None, float(r), _p(cell_r), 0, _p(offsets), _p(flat), 0, self._threads)
        return offsets, flat

    def query(self, x: np.ndarray, k: int = 1, return_distance: bool = True):
        x = np.ascontiguousarray(x, np.float64)
        if x.ndim == 1:
            x = x[None, :]
        m = x.shape[0]
        n = len(self._data)
        if not 1 <= k <= n:
            message = f"k must be in [1, {n}]"
            raise ValueError(message)
        # about two points per cell
        lo, hi = self._data.min(axis=0), self._data.max(axis=0)
        vol = float(np.prod(np.maximum(hi - lo, 1e-3)))
        cell = max((2.0 * vol / n) ** (1 / 3), 1e-3)
        idx = np.empty((m, k), np.int64)
        dist = np.empty((m, k), np.float64)
        code = _lib().fjg_knn_f64(_p(self._data), n, _p(x), m, k, cell, _p(idx), _p(dist), self._threads)
        if code:
            message = f"kNN query failed (code {code}; 3 = non-finite query)"
            raise ValueError(message)
        return (dist, idx) if return_distance else idx


