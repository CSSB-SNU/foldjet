"""Native geometry kernels: cell lists, neighbour search, SASA, hydrogen bonds, token-wise copy.

C++ in ``_native/fjstruct_geom.cpp`` (built by ``_native/build.sh`` into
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

from foldjet.data.structure._lib import load_native

__all__ = [
    "CellList",
    "KDTree",
    "copy_generated_coordinates",
    "distance",
    "distance_sq",
    "get_molecule_indices",
    "get_residues",
    "hbond",
    "molecule_labels",
    "protor_radii",
    "sasa",
    "single_radii",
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
    dll = load_native("fjgeom")
    _prototypes(dll)
    return dll


def _prototypes(d: C.CDLL) -> None:
    vp, i64, _i32, f32, f64, ci = (
        C.c_void_p,
        C.c_int64,
        C.c_int32,
        C.c_float,
        C.c_double,
        C.c_int,
    )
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
        "fjg_sasa": (ci, [vp, vp, vp, vp, i64, vp, i64, ci, vp, ci]),
        "fjg_hbond": (vp, [vp, i64, i64, vp, vp, vp, i64, vp, i64, f32, f64, ci, vp]),
        "fjg_hbond_get": (None, [vp, vp, vp]),
        "fjg_hbond_free": (None, [vp]),
        "fjg_components": (i64, [i64, vp, i64, i64, vp]),
        "fjg_copy_coords": (
            i64,
            [vp, vp, vp, vp, i64, vp, vp, vp, vp, vp, i64, vp, vp, vp, vp, i64],
        ),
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
    shifts = np.array(
        [
            i * box[0] + j * box[1] + k * box[2]
            for i in (-1, 0)
            for j in (-1, 0)
            for k in (-1, 0)
        ]
    )
    cand = base[..., None, :] + shifts
    best = np.argmin((cand * cand).sum(-1), axis=-1)
    return np.take_along_axis(cand, best[..., None, None], axis=-2)[..., 0, :].astype(
        diff.dtype
    )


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
            _p(coord),
            self._n,
            float(self._cell_size),
            _p(sel8),
            self._n,
            _p(box9),
            C.byref(err),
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
        rad = (
            np.ascontiguousarray(radius, np.float32)
            if mode == 0
            else np.zeros(1, np.float32)
        )
        if mode == 0:
            r_ptr = _p(rad) if multi_radius else None
            r0 = float(rad[0])
            cell_r = (
                np.ceil(rad / self._cell_size).astype(np.int32)
                if multi_radius
                else np.full(m, int(np.ceil(rad[0] / self._cell_size)), np.int32)
            )
        else:
            r_ptr, r0 = None, 0.0
        cell_r = np.ascontiguousarray(cell_r, np.int32)
        if as_mask:
            mask = np.zeros((m, self._n), np.uint8)
            lib.fjg_cl_mask_f32(
                self._h, _p(q), m, r_ptr, r0, _p(cell_r), mode, _p(mask), self._n, nt
            )
            out = mask.view(bool)
            return out if multi_coord else out[0]
        counts = np.zeros(m, np.int64)
        lib.fjg_cl_count_f32(
            self._h, _p(q), m, r_ptr, r0, _p(cell_r), mode, _p(counts), nt
        )
        width = int(counts.max()) if m else 0
        out = np.full((m, width), -1, np.int32)
        if width:
            lib.fjg_cl_fill_f32(
                self._h, _p(q), m, r_ptr, r0, _p(cell_r), mode, None, _p(out), width, nt
            )
        return out if multi_coord else out[0]

    # -- API
    def get_atoms(
        self, coord: np.ndarray, radius: float | np.ndarray, as_mask: bool = False
    ) -> np.ndarray:
        """Indices (or boolean mask) of the atoms within ``radius`` of ``coord``."""
        if len(coord) == 0:
            return np.array([], dtype=bool if as_mask else np.int32)
        q, r, multi_r, multi_c = self._prep(coord, radius, np.float32)
        return self._run(q, r, multi_r, 0, None, as_mask, multi_c)

    def get_atoms_in_cells(
        self,
        coord: np.ndarray,
        cell_radius: int | np.ndarray = 1,
        as_mask: bool = False,
    ) -> np.ndarray:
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
            matrix[sel, :] = self.get_atoms(
                self._coord[sel], threshold_distance, as_mask=True
            )
            return matrix
        return self.get_atoms(self._coord, threshold_distance, as_mask=True)

    def get_atoms_csr(
        self, coord: np.ndarray, radius: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sparse radius query: ``offsets[m+1]`` and ``indices`` (row ``i`` = ``indices[offsets[i]:offsets[i+1]]``)."""
        q, r, multi_r, _ = self._prep(np.atleast_2d(coord), radius, np.float32)
        m = q.shape[0]
        lib = _lib()
        rad = np.ascontiguousarray(r, np.float32)
        r_ptr = _p(rad) if multi_r else None
        r0 = float(rad[0])
        cell_r = (
            np.ceil(rad / self._cell_size).astype(np.int32)
            if multi_r
            else np.full(m, int(np.ceil(rad[0] / self._cell_size)), np.int32)
        )
        counts = np.zeros(m, np.int64)
        lib.fjg_cl_count_f32(
            self._h, _p(q), m, r_ptr, r0, _p(cell_r), 0, _p(counts), self._threads
        )
        offsets = np.zeros(m + 1, np.int64)
        np.cumsum(counts, out=offsets[1:])
        out = np.empty(int(offsets[-1]), np.int32)
        if len(out):
            lib.fjg_cl_fill_f32(
                self._h,
                _p(q),
                m,
                r_ptr,
                r0,
                _p(cell_r),
                0,
                _p(offsets),
                _p(out),
                0,
                self._threads,
            )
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

    def __init__(
        self, data: np.ndarray, metric: str = "euclidean", *, threads: int | None = None
    ) -> None:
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
            h = _lib().fjg_cl_new_f64(
                _p(self._data),
                len(self._data),
                cell,
                None,
                len(self._data),
                C.byref(err),
            )
            if not h:
                message = f"grid construction failed (code {err.value})"
                raise ValueError(message)
            self._grids[cell] = h
        return h

    def __del__(self) -> None:
        for h in getattr(self, "_grids", {}).values():
            _lib().fjg_cl_free_f64(h)
        self._grids = {}

    def query_radius(
        self,
        x: np.ndarray,
        r: float | np.ndarray,
        return_distance: bool = False,
        *,
        sort_results: bool = False,
    ):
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
        lib.fjg_cl_count_f64(
            h, _p(x), m, _p(radii), 0.0, _p(cell_r), 0, _p(counts), self._threads
        )
        offsets = np.zeros(m + 1, np.int64)
        np.cumsum(counts, out=offsets[1:])
        flat = np.empty(int(offsets[-1]), np.int32)
        if len(flat):
            lib.fjg_cl_fill_f64(
                h,
                _p(x),
                m,
                _p(radii),
                0.0,
                _p(cell_r),
                0,
                _p(offsets),
                _p(flat),
                0,
                self._threads,
            )
        rows = [flat[offsets[i] : offsets[i + 1]].astype(np.intp) for i in range(m)]
        if return_distance or sort_results:
            dists = [
                np.sqrt(((self._data[rows[i]] - x[i]) ** 2).sum(axis=1))
                for i in range(m)
            ]
            if sort_results:
                order = [np.argsort(d, kind="stable") for d in dists]
                rows = [a[o] for a, o in zip(rows, order, strict=True)]
                dists = [d[o] for d, o in zip(dists, order, strict=True)]
            if return_distance:
                return rows, dists
        return rows

    def query_radius_csr(
        self, x: np.ndarray, r: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sparse form of :meth:`query_radius` for one radius: ``(offsets, indices)``."""
        x = np.ascontiguousarray(x, np.float64)
        m = x.shape[0]
        cell = float(r) if r > 0 else 1.0
        h = self._grid(cell)
        cell_r = np.full(m, 1, np.int32)
        counts = np.zeros(m, np.int64)
        lib = _lib()
        lib.fjg_cl_count_f64(
            h, _p(x), m, None, float(r), _p(cell_r), 0, _p(counts), self._threads
        )
        offsets = np.zeros(m + 1, np.int64)
        np.cumsum(counts, out=offsets[1:])
        flat = np.empty(int(offsets[-1]), np.int32)
        if len(flat):
            lib.fjg_cl_fill_f64(
                h,
                _p(x),
                m,
                None,
                float(r),
                _p(cell_r),
                0,
                _p(offsets),
                _p(flat),
                0,
                self._threads,
            )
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
        code = _lib().fjg_knn_f64(
            _p(self._data), n, _p(x), m, k, cell, _p(idx), _p(dist), self._threads
        )
        if code:
            message = f"kNN query failed (code {code}; 3 = non-finite query)"
            raise ValueError(message)
        return (dist, idx) if return_distance else idx


# ------------------------------------------------------------------------------------------
# SASA
# ------------------------------------------------------------------------------------------
_SOLVENT = ("HOH", "DOD", "SOL", "WAT", "H2O", "TIP3", "TIP4", "TIP5")

_PROTOR = {
    ("C", 3, 0): 1.61, ("C", 3, 1): 1.76, ("C", 4, 1): 1.88, ("C", 4, 2): 1.88, ("C", 4, 3): 1.88,
    ("N", 3, 0): 1.64, ("N", 3, 1): 1.64, ("N", 3, 2): 1.64, ("N", 4, 3): 1.64,
    ("O", 1, 0): 1.42, ("O", 2, 1): 1.46,
    ("S", 1, 0): 1.77, ("S", 2, 0): 1.77, ("S", 2, 1): 1.77,
    ("F", 1, 0): 1.47, ("CL", 1, 0): 1.75, ("BR", 1, 0): 1.85, ("I", 1, 0): 1.98,
}  # fmt: skip

_SINGLE = {
    "H": 1.10, "HE": 1.40, "LI": 1.81, "BE": 1.53, "B": 1.92, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "NE": 1.54, "NA": 2.27, "MG": 1.73, "AL": 1.84, "SI": 2.10, "P": 1.80, "S": 1.80, "CL": 1.75, "AR": 1.88,
    "K": 2.75, "CA": 2.31, "GA": 1.87, "GE": 2.11, "AS": 1.85, "SE": 1.90, "BR": 1.83, "KR": 2.02,
    "RB": 3.03, "SR": 2.49, "IN": 1.93, "SN": 2.17, "SB": 2.06, "TE": 2.06, "I": 1.98, "XE": 2.16,
    "CS": 3.43, "BA": 2.68, "TL": 1.96, "PB": 2.02, "BI": 2.07, "PO": 1.97, "AT": 2.02, "RN": 2.20,
    "FR": 3.48, "RA": 2.83, "FE": 2.05, "CU": 2.00, "ZN": 2.10, "MN": 2.05, "CO": 2.00, "NI": 2.00,
    "MO": 2.10, "RU": 2.05, "W": 2.10, "PT": 2.05, "AU": 2.10,
}  # fmt: skip
# ProtOr: Tsai et al. 1999; main-group single-atom radii: Mantina et al. 2009 (transition metals: RDKit)


def single_radii(element: np.ndarray, default: float = 1.8) -> np.ndarray:
    """Per-atom single-atom van-der-Waals radius from the element symbol (float32)."""
    uniq, inv = np.unique(np.char.upper(np.asarray(element, str)), return_inverse=True)
    table = np.array([_SINGLE.get(e, default) for e in uniq.tolist()], np.float32)
    return table[inv.reshape(-1)]


def ccd_residue_info(
    ccd: object,
) -> Callable[[str], tuple[list[tuple[str, str]], dict[str, str]]]:
    """``residue_info`` for :func:`protor_radii` / :func:`sasa` from a :class:`~foldjet.data.structure.ccd.CcdIndex`."""

    def info(res_name: str) -> tuple[list[tuple[str, str]], dict[str, str]]:
        comp = ccd.component(res_name, keep_leaving_atoms=True, keep_hydrogens=True)
        if comp is None:
            message = f"No bond information found for residue '{res_name}'"
            raise KeyError(message)
        names = comp.atom_name.tolist()
        bonds = (
            [(names[i], names[j]) for i, j in np.asarray(comp.bonds)[:, :2].tolist()]
            if comp.bonds is not None
            else []
        )
        return bonds, dict(zip(names, comp.element.tolist(), strict=True))

    return info


def protor_radii(
    res_name: np.ndarray,
    atom_name: np.ndarray,
    residue_info: Callable[[str], tuple[list[tuple[str, str]], dict[str, str] | None]],
    default: float = 1.8,
) -> np.ndarray:
    """Per-atom ProtOr radius (heavy atoms).

    ``residue_info(res_name)`` returns ``(bonds, elements)``: the ``(atom_1, atom_2)`` name pairs of the
    residue's chemical-component bonds (hydrogens included) and a name -> element mapping (``None``: the
    element is the first character of the atom name, as biotite 1.x).  A residue or atom it does not
    know raises ``KeyError`` as the reference does.
    """
    res = np.asarray(res_name, str)
    atm = np.asarray(atom_name, str)
    key = np.char.add(np.char.add(np.char.upper(res), "\x00"), atm)
    uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
    cache: dict[str, dict[str, float | None]] = {}
    vals = np.empty(len(uniq), np.float32)
    for u, f in enumerate(first.tolist()):
        rn = str(res[f]).upper()
        an = str(atm[f])
        if an[:1] == "H":
            message = f"Calculating the ProtOr radius for the hydrogen atom '{an}' is not meaningful"
            raise ValueError(message)
        table = cache.get(rn)
        if table is None:
            groups: dict[str, list | tuple] = {}
            bonds, elements = residue_info(rn)

            def elem(name: str, elements: dict[str, str] | None = elements) -> str:
                return name[0] if elements is None else elements[name]

            for a1, a2 in bonds:
                for main, bound in ((a1, a2), (a2, a1)):
                    el = elem(main)
                    if el in ("H", "D"):
                        continue
                    if el not in ("C", "N", "O", "S"):
                        groups[main] = ()
                        continue
                    g = groups.get(main, [el, 0, 0])
                    g[1] += 1
                    if elem(bound) in ("H", "D"):
                        g[2] += 1
                    groups[main] = g
            table = {a: _PROTOR.get(tuple(g)) for a, g in groups.items()}
            cache[rn] = table
        if an not in table:
            message = f"Residue '{rn}' does not contain an atom named '{an}'"
            raise KeyError(message)
        r = table[an]
        vals[u] = default if r is None else r
    return vals[inv.reshape(-1)]


@lru_cache(maxsize=1)
def ion_residue_names() -> tuple[str, ...]:
    """Component codes of the monoatomic ions (one atom, alphabetic formula, from the CCD)."""
    lines = (_DIR.parent / "geom_ion_names.txt").read_text().splitlines()
    return tuple(s for s in lines if s and not s.startswith("#"))


@lru_cache(maxsize=8)
def _fibonacci(n: int) -> np.ndarray:
    phi = (3 - np.sqrt(5)) * np.pi * np.arange(n)
    z = np.linspace(1 - 1.0 / n, 1.0 / n - 1, n)
    radius = np.sqrt(1 - z * z)
    pts = np.zeros((n, 3))
    pts[:, 0] = radius * np.cos(phi)
    pts[:, 1] = radius * np.sin(phi)
    pts[:, 2] = z
    return pts.astype(np.float32)


def sasa(
    array: object,
    probe_radius: float = 1.4,
    atom_filter: np.ndarray | None = None,
    ignore_ions: bool = True,
    point_number: int = 1000,
    point_distr: str | Callable[[int], np.ndarray] = "Fibonacci",
    vdw_radii: str | np.ndarray = "ProtOr",
    *,
    residue_info: Callable[[str], tuple[list[tuple[str, str]], dict[str, str] | None]]
    | None = None,
    ions: str | tuple[str, ...] = "ccd",
    threads: int | None = None,
) -> np.ndarray:
    """Atom-wise solvent-accessible surface area (Shrake-Rupley); NaN where not computed.

    ``vdw_radii``: ``"ProtOr"`` (needs ``residue_info``), ``"Single"`` or a per-atom array
    (the radii BoltzGen passes).  Waters and monoatomic ions are not surface atoms (ions
    optionally), non-finite coordinates are skipped.  ``ions``: ``"ccd"`` (residue codes of the
    monoatomic-ion components, biotite 2.0), ``"element"`` (residue name equal to the element, biotite
    1.x, which also drops the atoms of residues named ``C``, ``N``, ...) or an explicit code list.
    """
    n = len(array)
    coord = np.ascontiguousarray(array.coord, np.float32)
    sasa_f = np.ones(n, bool) if atom_filter is None else np.array(atom_filter, bool)
    sasa_f &= np.isfinite(coord).all(axis=-1)
    occl_f = np.ones(n, bool)
    keep = ~np.isin(array.res_name, _SOLVENT)
    sasa_f &= keep
    occl_f &= keep
    if ignore_ions:
        if ions == "ccd":
            keep = ~np.isin(array.res_name, ion_residue_names())
        elif ions == "element":  # biotite 1.x: a residue named like its element
            keep = ~(array.res_name == array.element)
        else:
            keep = ~np.isin(array.res_name, list(ions))
        sasa_f &= keep
        occl_f &= keep
    if callable(point_distr):
        sphere = np.ascontiguousarray(point_distr(point_number), np.float32)
    elif point_distr == "Fibonacci":
        sphere = np.ascontiguousarray(_fibonacci(point_number))
    else:
        message = f"'{point_distr}' is not a valid point distribution"
        raise ValueError(message)
    if isinstance(vdw_radii, np.ndarray):
        radii = vdw_radii.astype(np.float32)
        if len(radii) != n:
            message = f"Amount VdW radii ({len(radii)}) and amount of atoms ({n}) are not equal"
            raise ValueError(message)
    elif vdw_radii == "ProtOr":
        heavy = (array.element != "H") & (array.element != "D")
        sasa_f &= heavy
        occl_f &= heavy
        radii = np.full(n, np.nan, np.float32)
        if residue_info is None:
            message = "vdw_radii='ProtOr' needs residue_info (see ccd_residue_info), or pass per-atom radii"
            raise ValueError(message)
        radii[occl_f] = protor_radii(
            array.res_name[occl_f], array.atom_name[occl_f], residue_info
        )
    elif vdw_radii == "Single":
        radii = np.full(n, np.nan, np.float32)
        radii[occl_f] = single_radii(array.element[occl_f])
    else:
        message = f"'{vdw_radii}' is not a valid radii set"
        raise KeyError(message)
    radii = np.ascontiguousarray(radii + np.float32(probe_radius), np.float32)
    if coord.shape[0] == 0 or not occl_f.any() or len(sphere) == 0:
        message = "Coordinates are empty"
        raise ValueError(message)
    out = np.empty(n, np.float32)
    s8, o8 = (
        np.ascontiguousarray(sasa_f, np.uint8),
        np.ascontiguousarray(occl_f, np.uint8),
    )
    code = _lib().fjg_sasa(
        _p(coord),
        _p(radii),
        _p(s8),
        _p(o8),
        n,
        _p(sphere),
        len(sphere),
        int(point_number),
        _p(out),
        threads or default_threads(),
    )
    if code:
        message = f"sasa failed (code {code}; 2 = grid too large)"
        raise ValueError(message)
    return out


# ------------------------------------------------------------------------------------------
# hbond
# ------------------------------------------------------------------------------------------
def _bonded_h(array: object, donor_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(array)
    h_mask = (array.element == "H") | (array.element == "D")
    donor_h = np.zeros(n, bool)
    assoc = np.full(n, -1, np.int64)
    b = array.bonds.as_array()
    if len(b):
        i, j = b[:, 0].astype(np.int64), b[:, 1].astype(np.int64)
        d = np.concatenate([i, j])
        h = np.concatenate([j, i])
        ok = donor_mask[d] & h_mask[h]
        d, h = d[ok], h[ok]
        order = np.argsort(
            d, kind="stable"
        )  # donors in ascending order; the later donor wins
        d, h = d[order], h[order]
        donor_h[h] = True
        assoc[h] = d
    return donor_h, assoc


def _bonded_h_via_distance(
    array: object, donor_mask: np.ndarray, box: np.ndarray | None, same_residue: str
) -> tuple[np.ndarray, np.ndarray]:
    n = len(array)
    if same_residue == "residue":  # biotite 2.0: the residue the atom sits in
        starts = array.get_residue_starts(add_exclusive_stop=True)
        residue_key = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    else:  # biotite 1.x: equal residue number
        residue_key = np.asarray(array.res_id)
    h_mask = (array.element == "H") | (array.element == "D")
    donor_h = np.zeros(n, bool)
    assoc = np.full(n, -1, np.int64)
    donors = np.flatnonzero(donor_mask)
    hyd = np.flatnonzero(h_mask)
    if len(donors) == 0 or len(hyd) == 0:
        return donor_h, assoc
    coord = np.asarray(array.coord, np.float32)
    cl = CellList(coord[hyd], 1.5, periodic=box is not None, box=box)
    offsets, idx = cl.get_atoms_csr(coord[donors], 1.5)
    for k, d in enumerate(donors):
        cand = hyd[np.unique(idx[offsets[k] : offsets[k + 1]])]
        cand = cand[residue_key[cand] == residue_key[d]]
        assoc[cand] = d
        donor_h[cand] = True
    return donor_h, assoc


def _hbond_core(
    coord: np.ndarray,
    donor_h_i: np.ndarray,
    donor_of_h: np.ndarray,
    acceptor_i: np.ndarray,
    box: np.ndarray | None,
    cutoff_dist: float,
    cutoff_angle: float,
    threads: int,
) -> tuple[np.ndarray, np.ndarray]:
    m, n = coord.shape[0], coord.shape[1]
    coord = np.ascontiguousarray(coord, np.float32)
    box32 = None if box is None else np.ascontiguousarray(box, np.float32)
    dh = np.ascontiguousarray(donor_h_i, np.int64)
    dof = np.ascontiguousarray(donor_of_h, np.int64)
    acc = np.ascontiguousarray(acceptor_i, np.int64)
    cnt = C.c_int64(0)
    h = _lib().fjg_hbond(
        _p(coord), m, n, _p(box32), _p(dh), _p(dof), len(dh), _p(acc), len(acc),
        float(cutoff_dist), float(np.deg2rad(cutoff_angle)), threads, C.byref(cnt),
    )  # fmt: skip
    if not h:
        message = "hbond cell list construction failed"
        raise ValueError(message)
    t = cnt.value
    trip = np.empty((t, 3), np.int64)
    mask = np.empty((m, t), np.uint8)
    _lib().fjg_hbond_get(h, _p(trip), _p(mask))
    _lib().fjg_hbond_free(h)
    return trip, mask.view(bool)


def hbond(
    atoms: object,
    selection1: np.ndarray | None = None,
    selection2: np.ndarray | None = None,
    selection1_type: str = "both",
    cutoff_dist: float = 2.5,
    cutoff_angle: float = 120,
    donor_elements: tuple[str, ...] = ("O", "N", "S"),
    acceptor_elements: tuple[str, ...] = ("O", "N", "S"),
    periodic: bool = False,
    *,
    same_residue: str = "residue",
    threads: int | None = None,
) -> np.ndarray:
    """Hydrogen bonds of one model as ``(donor, hydrogen, acceptor)`` index triplets.

    Criteria (biotite's): hydrogen-acceptor distance <= ``cutoff_dist`` and the angle
    donor-hydrogen-acceptor above ``cutoff_angle`` degrees.  ``atoms`` is an AtomArray (one model,
    ``coord`` ``[N, 3]``) with ``element`` and, preferably, ``bonds`` (without bonds, hydrogens within
    1.5 A in the same residue, ``same_residue="residue"`` (biotite 2.0) or ``"res_id"`` (1.x: equal
    residue number), are taken as bonded).  Rows come in the reference order
    (per selection combination, acceptor-major).
    """
    nt = threads or default_threads()
    n = len(atoms)
    coord = np.asarray(atoms.coord, np.float32)[None]
    box = None
    if periodic:
        box = np.asarray(atoms.box, np.float32)
        if box.ndim == 2:
            box = box[None]
    d_el = np.isin(atoms.element, donor_elements)
    a_el = np.isin(atoms.element, acceptor_elements)
    sel1 = np.ones(n, bool) if selection1 is None else np.asarray(selection1, bool)
    sel2 = np.ones(n, bool) if selection2 is None else np.asarray(selection2, bool)

    def one(donor_mask: np.ndarray, acceptor_mask: np.ndarray) -> np.ndarray:
        donor_mask = donor_mask & d_el
        acceptor_mask = acceptor_mask & a_el
        if atoms.bonds is not None:
            dh_mask, assoc = _bonded_h(atoms, donor_mask)
        else:
            dh_mask, assoc = _bonded_h_via_distance(
                atoms, donor_mask, None if box is None else box[0], same_residue
            )
        dh = np.flatnonzero(dh_mask)
        acc = np.flatnonzero(acceptor_mask)
        if len(dh) == 0 or len(acc) == 0:
            return np.zeros((0, 3), np.int64)
        trip, _ = _hbond_core(
            coord, dh, assoc[dh], acc, box, cutoff_dist, cutoff_angle, nt
        )
        return trip

    if selection1_type == "both":
        overlap = sel1 & sel2
        excl1, excl2 = sel1 & ~overlap, sel2 & ~overlap
        sels = [excl1, excl2, overlap]
        parts = []
        for a, b in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
            if sels[a].any() and sels[b].any():
                parts.append(one(sels[a], sels[b]))
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, 3), np.int64)
    if selection1_type == "donor":
        return one(sel1, sel2)
    if selection1_type == "acceptor":
        return one(sel2, sel1)
    message = f"Unknown selection type '{selection1_type}'"
    raise ValueError(message)


# ------------------------------------------------------------------------------------------
# token-wise copy by atom name
# ------------------------------------------------------------------------------------------
def _intern(*arrays: np.ndarray) -> list[np.ndarray]:
    allv = np.concatenate([np.asarray(a, str) for a in arrays])
    _, inv = np.unique(allv, return_inverse=True)
    inv = inv.reshape(-1).astype(np.int32)
    out, pos = [], 0
    for a in arrays:
        out.append(np.ascontiguousarray(inv[pos : pos + len(a)]))
        pos += len(a)
    return out


def copy_generated_coordinates(
    generated: object,
    input_array: object,
    *,
    names_of_missing: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, np.ndarray]]]:
    """The token loop of RFD4's ``copy_generated_coordinates_to_input``, natively.

    For every input token (ascending ``token_id``): a single-atom atomized token gets the generated
    coordinate (case 1); a token with the same residue name and atom-name set gets its coordinates
    by atom name (case 2); otherwise the matching names are copied (case 3), input atoms whose name
    the generated token lacks are flagged and the generated atoms without an input atom are listed.

    Returns ``(coord, case, extra_mask, missing)`` with ``coord`` the updated copy of the input
    coordinates, ``case`` per token, ``extra_mask`` per input atom and ``missing`` the list of
    ``(token_id, generated_atom_indices)`` for case-3 tokens (one entry per missing atom name).
    """
    if set(np.unique(input_array.token_id).tolist()) != set(
        np.unique(generated.token_id).tolist()
    ):
        message = "Input and generated atom arrays must have the same tokens"
        raise AssertionError(message)
    gen_tok = np.ascontiguousarray(generated.token_id, np.int64)
    in_tok = np.ascontiguousarray(input_array.token_id, np.int64)
    g_res, i_res = _intern(generated.res_name, input_array.res_name)
    g_name, i_name = _intern(generated.atom_name, input_array.atom_name)
    gen_coord = np.ascontiguousarray(generated.coord, np.float32)
    in_coord = np.array(input_array.coord, np.float32, order="C")
    atomize = np.ascontiguousarray(input_array.atomize, np.uint8)
    ni = len(in_tok)
    ntok = len(np.unique(in_tok))
    case = np.zeros(ntok, np.int32)
    extra = np.zeros(ni, np.uint8)
    n_out = C.c_int64(0)
    cap = max(16, 4 * ntok)
    while True:
        miss = np.zeros(2 * cap, np.int64)
        nmiss = _lib().fjg_copy_coords(
            _p(gen_tok), _p(g_res), _p(g_name), _p(gen_coord), len(gen_tok), _p(in_tok), _p(i_res), _p(i_name),
            _p(atomize), _p(in_coord), ni, C.byref(n_out), _p(case), _p(extra), _p(miss), cap,
        )  # fmt: skip
        if nmiss <= cap:
            break
        cap = int(nmiss)
    tokens = np.unique(in_tok)
    bad = np.flatnonzero(case < 0)
    if len(bad):
        code = int(case[bad[0]])
        message = {
            -1: "Input and generated atom arrays must have the same tokens",
            -2: "Generated token should also be single-atom",
            -3: "shape mismatch: duplicate atom names with different counts in a token",
        }[code]
        raise (AssertionError if code in (-1, -2) else ValueError)(message)
    missing: list[tuple[int, np.ndarray]] = []
    if nmiss:
        rows = miss[: 2 * nmiss].reshape(-1, 2)
        for rank in np.unique(rows[:, 0]):
            missing.append((int(tokens[rank]), rows[rows[:, 0] == rank, 1].copy()))
    return in_coord, case, extra.view(bool), missing


# ------------------------------------------------------------------------------------------
# molecules (connected components of the bond graph)
# ------------------------------------------------------------------------------------------
def molecule_labels(bonds: object, atom_count: int | None = None) -> np.ndarray:
    """Per-atom molecule number (``int32``), molecules numbered by their lowest atom index."""
    arr = bonds.as_array() if hasattr(bonds, "as_array") else np.asarray(bonds)
    n = int(atom_count if atom_count is not None else bonds.get_atom_count())
    arr = np.ascontiguousarray(arr, np.int64)
    label = np.empty(n, np.int32)
    code = _lib().fjg_components(
        n,
        _p(arr),
        arr.shape[1] if arr.ndim == 2 and arr.size else 2,
        len(arr),
        _p(label),
    )
    if code < 0:
        message = "bond index out of range"
        raise IndexError(message)
    return label


def get_molecule_indices(array: object) -> list[np.ndarray]:
    """Sorted atom indices of every molecule, molecules ordered by lowest atom index."""
    bonds = (
        array
        if hasattr(array, "as_array") and not hasattr(array, "coord")
        else getattr(array, "bonds", None)
    )
    if bonds is None:
        message = "An associated BondList is required"
        raise ValueError(message)
    label = molecule_labels(bonds)
    order = np.argsort(label, kind="stable")
    counts = np.bincount(label)
    return np.split(order.astype(np.int64), np.cumsum(counts)[:-1])


def get_residues(array: object) -> tuple[np.ndarray, np.ndarray]:
    """Residue ids and residue names, one entry per residue."""
    starts = array.get_residue_starts()
    return array.res_id[starts], array.res_name[starts]
