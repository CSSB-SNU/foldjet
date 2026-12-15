"""``foldjet.data.featurise.cif.write`` with its loop rows formatted natively.

Same text as that module's pure-Python writer (checked on real structure files): categories
and items are ordered, single-row categories written, and loops laid out here exactly as it
does; only the per-value quoting and column padding of the loops (the bulk of the time) is C++.
A loop holding a non-ASCII value or a value with a newline takes the Python writer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from foldjet.structure._lib import lib, ptr

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = ["write"]


def _loop_rows(columns: list[list[str]]) -> str | None:
    arrays = [np.ascontiguousarray(np.array(c, dtype=np.str_)) for c in columns]
    nrows = len(columns[0])
    ncols = len(arrays)
    widths = np.array([max(a.dtype.itemsize // 4, 1) for a in arrays], np.int64)
    pointers = np.array([a.ctypes.data for a in arrays], np.uintp)
    cap = int(nrows * (int(widths.sum()) * 2 + ncols * 4 + 8) + 64)
    out = np.empty(cap, np.uint8)
    n = lib().fj_cif_loop_rows(ptr(pointers), ptr(widths), ncols, nrows, ptr(out), cap)
    if n >= 2**63:
        return None
    return out[:n].tobytes().decode("ascii")


def write(cif: Mapping[str, Sequence[str]]) -> str:
    """The CIF text of one block (see :func:`foldjet.data.featurise.cif.write`)."""
    from foldjet.data.featurise import cif as reference  # noqa: PLC0415

    name = cif.get("data_")
    if not name:
        return reference.write(cif)
    groups: dict[str, list[str]] = {}
    for key in cif:
        if key != "data_":
            groups.setdefault(key.split(".", 1)[0], []).append(key)
    out = [f"data_{name[0]}\n#\n"]
    for category in sorted(groups, key=reference._category_order):  # noqa: SLF001
        keys = groups[category]
        keys.sort(key=reference._atom_site_key if category == "_atom_site" else None)  # noqa: SLF001
        columns = [[str(v) for v in cif[k]] for k in keys]
        rows = len(columns[0])
        if rows == 1 and category != "_atom_site":
            out.append(reference.write({"data_": name, **{k: cif[k] for k in keys}}).split("#\n", 1)[1])
            continue
        body = _loop_rows(columns) if rows > 1 and all(len(c) == rows for c in columns) else None
        if body is None:
            out.append(reference.write({"data_": name, **{k: cif[k] for k in keys}}).split("#\n", 1)[1])
            continue
        out.append("loop_\n" + "".join(f"{k}\n" for k in keys) + body + "#\n")
    return "".join(out)


def parse(text: str) -> dict[str, list[str]]:
    """One data block as ``{"data_": [name], "_cat.item": [values], ...}``.

    The dictionary :func:`foldjet.data.featurise.cif.parse` returns, tokenised and assembled
    natively. A text that parser would reject, or one with a non-ASCII character, is handed to it
    so the result, or the exception, is its own.
    """
    import ctypes as C  # noqa: PLC0415

    from foldjet.data.featurise import cif as reference  # noqa: PLC0415

    raw = text.encode("utf-8")
    status = C.c_int(0)
    d = lib()
    handle = d.fj_cifdict_parse(raw, len(raw), C.byref(status))
    try:
        if status.value:
            return reference.parse(text)
        klen, nkeys = C.c_size_t(), C.c_size_t()
        kaddr = d.fj_cifdict_keys(handle, C.byref(klen), C.byref(nkeys))
        keys = C.string_at(kaddr, klen.value).decode().split("\0")
        counts = np.ctypeslib.as_array((C.c_int64 * nkeys.value).from_address(d.fj_cifdict_counts(handle))).copy()
        vlen = C.c_size_t()
        vaddr = d.fj_cifdict_values(handle, C.byref(vlen))
        values = C.string_at(vaddr, vlen.value).decode().split("\0") if counts.sum() else []
    finally:
        d.fj_cifdict_free(handle)
    out: dict[str, list[str]] = {}
    at = 0
    for key, count in zip(keys, counts.tolist(), strict=True):
        out[key] = values[at : at + count]
        at += count
    return out
