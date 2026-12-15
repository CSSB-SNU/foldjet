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
