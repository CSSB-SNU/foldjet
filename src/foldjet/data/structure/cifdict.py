"""``foldjet.data.featurise.cif.write`` with its loop rows formatted natively.

Same text as that module's pure-Python writer (checked on real structure files): categories
and items are ordered, single-row categories written, and loops laid out here exactly as it
does; only the per-value quoting and column padding of the loops (the bulk of the time) is C++.
A loop holding a non-ASCII value or a value with a newline takes the Python writer.
"""

from __future__ import annotations

import ctypes as C
from collections.abc import MutableMapping
from typing import TYPE_CHECKING

import numpy as np

from foldjet.data.structure._lib import lib, ptr

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = ["LazyCifDict", "parse", "write"]


def _blob(column: Sequence[object]) -> bytes | None:
    try:
        return "\0".join(column).encode()  # type: ignore[arg-type]
    except TypeError:
        return "\0".join(map(str, column)).encode()
    except UnicodeEncodeError:
        return None


def _loop_rows(
    columns: list[Sequence[object]], threads: int | None = None
) -> str | None:
    """The loop body: one ``str.join`` per column in Python, quoting and padding in one native call."""
    from foldjet.data.structure.io import _threads

    nrows, ncols = len(columns[0]), len(columns)
    blobs = [_blob(c) for c in columns]
    if any(b is None for b in blobs):
        return None
    pointers = (C.c_char_p * ncols)(*blobs)
    lengths = np.array([len(b) for b in blobs], np.uintp)
    status = C.c_int(0)
    d = lib()
    nt = _threads(threads)
    handle = d.fj_cl_prepare(pointers, ptr(lengths), ncols, nrows, nt, C.byref(status))
    if status.value or not handle:
        return None
    try:
        out = np.empty(d.fj_cl_size(handle), np.uint8)
        d.fj_cl_fill(handle, ptr(out), nt)
    finally:
        d.fj_cl_free(handle)
    return out.tobytes().decode("ascii")


def write(cif: Mapping[str, Sequence[str]], *, threads: int | None = None) -> str:
    """The CIF text of one block (the reference is :func:`foldjet.data.featurise.cif.write_python`)."""
    from foldjet.data.featurise import cif as reference

    name = cif.get("data_")
    if not name:
        return reference.write_python(cif)
    groups: dict[str, list[str]] = {}
    for key in cif:
        if key != "data_":
            groups.setdefault(key.split(".", 1)[0], []).append(key)
    out = [f"data_{name[0]}\n#\n"]
    for category in sorted(groups, key=reference._category_order):
        keys = groups[category]
        keys.sort(key=reference._atom_site_key if category == "_atom_site" else None)
        columns = [cif[k] for k in keys]
        rows = len(columns[0])
        if rows == 1 and category != "_atom_site":
            out.append(
                reference.write_python(
                    {"data_": name, **{k: cif[k] for k in keys}}
                ).split("#\n", 1)[1]
            )
            continue
        body = (
            _loop_rows(columns, threads)
            if rows > 1 and all(len(c) == rows for c in columns)
            else None
        )
        if body is None:
            out.append(
                reference.write_python(
                    {"data_": name, **{k: cif[k] for k in keys}}
                ).split("#\n", 1)[1]
            )
            continue
        out.append("loop_\n" + "".join(f"{k}\n" for k in keys) + body + "#\n")
    return "".join(out)


class LazyCifDict(MutableMapping):
    """``{"data_": [name], "_cat.item": [values], ...}`` whose value lists are made on first access.

    The native parser's tokens stay in C++ (with the input bytes); a column is gathered and
    becomes a ``list[str]`` (one native gather + ``decode`` + ``str.split``) only when it is read.
    Equal to the plain dict :func:`foldjet.data.featurise.cif.parse` returns (same keys, same
    order, same lists).
    """

    def __init__(
        self, raw: bytes, handle: int, keys: list[str], counts: list[int]
    ) -> None:
        self._raw = raw  # the tokens point into it
        self._handle = handle
        self._index = {k: i for i, k in enumerate(keys)}
        self._counts = counts
        self._cache: dict[str, list[str]] = {}
        self._order = list(keys)

    def __del__(self) -> None:
        if getattr(self, "_handle", 0):
            lib().fj_dp_free(self._handle)
            self._handle = 0

    def __getitem__(self, key: str) -> list[str]:
        try:
            return self._cache[key]
        except KeyError:
            pass
        i = self._index[key]  # KeyError for a missing key
        if i < 0 or not self._counts[i]:
            column: list[str] = []
        else:
            d = lib()
            out = np.empty(d.fj_dp_column_size(self._handle, i), np.uint8)
            d.fj_dp_column_fill(self._handle, i, ptr(out))
            column = str(memoryview(out), "ascii").split("\0")
        self._cache[key] = column
        return column

    def __setitem__(self, key: str, value: list[str]) -> None:
        if key not in self._index:
            self._index[key] = -1
            self._order.append(key)
        self._cache[key] = value

    def __delitem__(self, key: str) -> None:
        del self._index[key]
        self._cache.pop(key, None)
        self._order.remove(key)

    def __iter__(self):
        return iter(self._order)

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, key: object) -> bool:
        return key in self._index

    def to_dict(self) -> dict[str, list[str]]:
        """Every column made: the plain dict."""
        return {k: self[k] for k in self._order}


def parse(
    text: str | bytes, *, threads: int | None = None
) -> LazyCifDict | dict[str, list[str]]:
    """One data block as ``{"data_": [name], "_cat.item": [values], ...}``.

    The mapping :func:`foldjet.data.featurise.cif.parse` returns (a :class:`LazyCifDict`: equal
    to that dict, columns made on first access), tokenised by ``threads`` native workers and
    assembled natively. A text that parser would reject, or one with a non-ASCII character, is
    handed to it so the result, or the exception, is its own.
    """
    from foldjet.data.structure.io import _threads

    raw = text if isinstance(text, bytes) else text.encode("utf-8")
    status = C.c_int(0)
    d = lib()
    handle = d.fj_dp_parse(raw, len(raw), _threads(threads), C.byref(status))
    if status.value or not handle:
        from foldjet.data.featurise import cif as reference

        return reference.parse_python(
            raw.decode("utf-8", "surrogateescape") if isinstance(text, bytes) else text
        )
    klen, nkeys = C.c_size_t(), C.c_size_t()
    kaddr = d.fj_dp_keys(handle, C.byref(klen), C.byref(nkeys))
    keys = C.string_at(kaddr, klen.value).decode().split("\0")
    counts = np.ctypeslib.as_array(
        (C.c_int64 * nkeys.value).from_address(d.fj_dp_counts(handle))
    ).tolist()
    return LazyCifDict(raw, handle, keys, counts)
