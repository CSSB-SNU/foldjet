"""ctypes wrappers for ``_native/fjstruct_bg.cpp`` (same shared library as the rest of ``foldjet.data.structure``)."""

from __future__ import annotations

import ctypes as C
from functools import lru_cache

import numpy as np

from foldjet.data.structure._lib import lib, ptr


@lru_cache(maxsize=1)
def _dll() -> C.CDLL:
    d = lib()
    vp, sz = C.c_void_p, C.c_size_t
    d.fjbg_span_intern.restype = vp
    d.fjbg_span_intern.argtypes = [vp, vp, sz, vp]
    d.fjbg_intern_count.restype = sz
    d.fjbg_intern_count.argtypes = [vp]
    d.fjbg_intern_str.restype = vp
    d.fjbg_intern_str.argtypes = [vp, sz, C.POINTER(sz)]
    d.fjbg_intern_blob.restype = vp
    d.fjbg_intern_blob.argtypes = [vp, C.POINTER(sz)]
    d.fjbg_intern_free.restype = None
    d.fjbg_intern_free.argtypes = [vp]
    return d


def intern_spans(address: int, spans: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """``(ids, strings)`` of buffer spans: int32 ids in first-occurrence order and the distinct texts."""
    n = len(spans)
    ids = np.empty(n, np.int32)
    if n == 0:
        return ids, []
    d = _dll()
    handle = d.fjbg_span_intern(address, ptr(spans), n, ptr(ids))
    length = C.c_size_t()
    a = d.fjbg_intern_blob(handle, C.byref(length))
    out = C.string_at(a, length.value).decode("utf-8", "replace").split("\x1f")[:-1]
    d.fjbg_intern_free(handle)
    return ids, out


@lru_cache(maxsize=1)
def _dll_fmt() -> C.CDLL:
    d = _dll()
    vp, sz = C.c_void_p, C.c_size_t
    d.fjbg_atom_site.restype = sz
    d.fjbg_atom_site.argtypes = (
        [sz, sz] + [vp] * 6 + [vp, sz] * 4 + [vp, sz] * 3 + [C.c_int64, vp, sz]
    )
    return d


def format_atom_site(
    xyz: tuple[list[float], list[float], list[float]],
    occ: list[float],
    bfac: list[float],
    res_of_atom: list[int],
    names: list[str],
    elems: list[str],
    alts: list[str],
    charges: list[str],
    groups: list[str],
    mids: list[str],
    tails: list[str],
    serial0: int = 1,
) -> str:
    """The rows of an ``_atom_site`` loop as one text block (see ``fjbg_atom_site`` for the layout)."""
    d = _dll_fmt()
    n = len(names)
    x, y, z = (np.ascontiguousarray(v, np.float64) for v in xyz)
    o = np.ascontiguousarray(occ, np.float64)
    b = np.ascontiguousarray(bfac, np.float64)
    ra = np.asarray(res_of_atom, np.int32)
    blobs = [
        ("\x1f".join(v) + "\x1f").encode()
        for v in (names, elems, alts, charges, groups, mids, tails)
    ]
    args: list = [n, len(groups), ptr(x), ptr(y), ptr(z), ptr(o), ptr(b), ptr(ra)]
    for blob in blobs:
        args += [blob, len(blob)]
    cap = max(64, n * 160)
    out = C.create_string_buffer(cap)
    got = d.fjbg_atom_site(*args, serial0, out, cap)
    if got > cap:
        out = C.create_string_buffer(got)
        got = d.fjbg_atom_site(*args, serial0, out, got)
    return out.raw[:got].decode()


def align(
    q: list[int],
    t: list[int],
    gapo: list[int],
    match: int,
    mismatch: int,
    gapo_open: int,
    gape: int,
) -> str:
    """Match string of ``fjbg_align``."""
    d = _dll()
    d.fjbg_align.restype = C.c_size_t
    d.fjbg_align.argtypes = (
        [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_void_p]
        + [C.c_int] * 4
        + [C.c_void_p, C.c_size_t]
    )
    qa = np.asarray(q, np.int32)
    ta = np.asarray(t, np.int32)
    ga = np.asarray(gapo, np.int32)
    cap = len(q) + len(t) + 8
    out = C.create_string_buffer(cap)
    got = d.fjbg_align(
        ptr(qa),
        len(q),
        ptr(ta),
        len(t),
        ptr(ga),
        match,
        mismatch,
        gapo_open,
        gape,
        out,
        cap,
    )
    return out.raw[:got].decode()


class FastColumns:
    """Column spans of one native block without the per-call item listing of ``CifBlock.spans``."""

    def __init__(self, block) -> None:
        self._b = block
        self._cats: dict[str, tuple[int, dict[str, int]]] = {}

    def category(self, name: str):
        got = self._cats.get(name)
        if got is None:
            d = lib()
            c = d.fj_res_cat_find(self._b._handle, name.encode())
            if c < 0:
                self._cats[name] = got = (-1, {})
            else:
                n = d.fj_res_nitems(self._b._handle, c)
                items = {
                    d.fj_res_item_name(self._b._handle, c, i).decode().lower(): i
                    for i in range(n)
                }
                self._cats[name] = got = (c, items)
        return got

    def spans(self, cat_index: int, item_index: int) -> np.ndarray:
        d = lib()
        n = C.c_size_t()
        address = d.fj_res_col(self._b._handle, cat_index, item_index, C.byref(n))
        if n.value == 0:
            return np.zeros(0, np.dtype([("off", "<u4"), ("len", "<u4")]))
        raw = (C.c_char * (8 * n.value)).from_address(address)
        return np.frombuffer(raw, np.dtype([("off", "<u4"), ("len", "<u4")]))
