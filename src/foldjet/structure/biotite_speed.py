"""Native text for biotite's looped CIF categories (what ``CIFFile.write`` spends its time in).

``fast_cif_serialization()`` replaces ``CIFCategory._serialize_looped`` for the duration with a
native pass that produces the same bytes (escape, column padding, row strip); a category holding
a non-ASCII value takes biotite's own method.  Used around upstream code that writes CIFs through
biotite -- RFD4's ``to_cif_file``, PXDesign's ``CIFWriter`` -- without touching their files.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator

import numpy as np

from foldjet.structure._lib import lib, ptr
from foldjet.structure.io import _threads

__all__ = ["fast_cif_serialization", "serialize_looped_native"]


def serialize_looped_native(category, threads: int | None = None) -> list[str] | None:  # noqa: ANN001
    """The lines biotite's ``_serialize_looped`` returns, or None when the native pass declines."""
    keys = ["_" + category._name + "." + key + " " for key in category.keys()]  # noqa: SLF001
    arrays = []
    for column in category.values():
        a = np.ascontiguousarray(column.as_array(str))
        if a.dtype.kind != "U":
            a = a.astype(str)
        arrays.append(a)
    nrows = category._row_count  # noqa: SLF001
    ncols = len(arrays)
    widths = np.array([a.dtype.itemsize // 4 for a in arrays], np.int64)
    pointers = np.array([a.ctypes.data for a in arrays], np.uintp)
    cap = int(nrows * (int(widths.sum()) * 3 + ncols * 4 + 8) + 64)
    out = np.empty(cap, np.uint8)
    n = lib().fj_serialize_looped_mt(ptr(pointers), ptr(widths), ncols, nrows, _threads(threads), ptr(out), cap)
    if n >= 2**63:
        return None
    return ["loop_", *keys, str(memoryview(out)[:n], "ascii")]


@contextlib.contextmanager
def fast_cif_serialization() -> Iterator[None]:
    """Use the native looped-category serialiser if a foreign CIFCategory is loaded."""
    mod = sys.modules.get("biotite.structure.io.pdbx.cif")
    if mod is None or getattr(mod, "__px_compat__", False) or getattr(mod, "__fj_native__", False):
        yield
        return
    category_cls = getattr(mod, "CIFCategory", None)
    if category_cls is None or not hasattr(category_cls, "_serialize_looped"):
        yield
        return
    original = category_cls._serialize_looped  # noqa: SLF001

    def _serialize_looped(self):  # noqa: ANN001, ANN202
        lines = serialize_looped_native(self)
        return original(self) if lines is None else lines

    category_cls._serialize_looped = _serialize_looped  # noqa: SLF001
    try:
        yield
    finally:
        category_cls._serialize_looped = original  # noqa: SLF001
