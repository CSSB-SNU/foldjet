"""ctypes wrappers for ``_native/fjstruct_bg.cpp`` (same shared library as the rest of ``foldjet.structure``)."""

from __future__ import annotations

import ctypes as C
from functools import lru_cache

import numpy as np

from foldjet.structure._lib import lib, ptr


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
    out = []
    length = C.c_size_t()
    for i in range(d.fjbg_intern_count(handle)):
        a = d.fjbg_intern_str(handle, i, C.byref(length))
        out.append(C.string_at(a, length.value).decode("utf-8", "replace"))
    d.fjbg_intern_free(handle)
    return ids, out
