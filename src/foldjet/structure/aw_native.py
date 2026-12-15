"""Python side of ``_native/fjstruct_parse.cpp``: the per-residue loops of the parse."""

from __future__ import annotations

import ctypes as C

import numpy as np

from foldjet.structure._lib import lib, ptr

_I64 = np.int64
_READY = False


def _proto() -> C.CDLL:
    global _READY  # noqa: PLW0603
    d = lib()
    if not _READY:
        d.fj_polymer_pairs.restype = C.c_int64
        d.fj_polymer_pairs.argtypes = [C.c_int64] + [C.c_void_p] * 9 + [C.c_int64, C.c_void_p]
        _READY = True
    return d


def polymer_pairs(chain: np.ndarray, tid: np.ndarray, res_id: np.ndarray, p0: np.ndarray, p1: np.ndarray,
                  csr: tuple[np.ndarray, np.ndarray, np.ndarray], res_of: np.ndarray, coord: int) -> np.ndarray:
    """``[K, 2]`` (leaving-side atom, entering-side atom) of each new link between consecutive residues."""
    d = _proto()
    n = len(chain)
    arrs = [np.ascontiguousarray(a, _I64) for a in (chain, tid, res_id, p0, p1, csr[0], csr[1], csr[2], res_of)]
    out = np.empty((max(n, 1), 2), _I64)
    k = d.fj_polymer_pairs(n, *[ptr(a) for a in arrs], coord, ptr(out))
    return out[:k].copy()
