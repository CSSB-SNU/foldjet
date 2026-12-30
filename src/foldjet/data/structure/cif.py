"""Canonical native mmCIF DOM (``CIFFile``, ``CIFBlock``, ``CIFCategory``, ``CIFColumn``).

Backed by FoldJet's C++ block scanner and looped-category writer (:mod:`foldjet.data.structure._lib`).
Shared across ``foldjet.data``, ``foldjet.models.design``, and upstream compatibility layers.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, MutableMapping
from enum import IntEnum

import numpy as np

__all__ = [
    "CIFBlock",
    "CIFCategory",
    "CIFColumn",
    "CIFData",
    "CIFFile",
    "MaskValue",
]


class MaskValue(IntEnum):
    PRESENT = 0
    INAPPLICABLE = 1
    MISSING = 2


def _arrayfy(data: object) -> np.ndarray:
    if not isinstance(data, (list, tuple, np.ndarray)) or isinstance(data, str):
        data = [data]
    elif len(data) == 0:
        message = "Array must contain at least one element"
        raise ValueError(message)
    return np.asarray(data)


_PX_READY: list[bool] = []


def _px_lib():
    """The native library with the ``fj_px_*`` prototypes set (once)."""
    import ctypes as C

    from foldjet.data.structure._lib import lib

    dll = lib()
    if not _PX_READY:
        vp, sz = C.c_void_p, C.c_size_t
        dll.fj_px_span_info.argtypes = [vp, vp, sz, vp, vp, vp]
        dll.fj_px_span_info.restype = None
        dll.fj_px_span_ucs4.argtypes = [vp, vp, sz, vp, C.c_int64]
        dll.fj_px_span_ucs4.restype = None
        _PX_READY.append(True)
    return dll


def _fix_text(value: str) -> str:
    """Normalise a multi-line CIF text field."""
    lines = value.split("\n")
    out = [lines[0].rstrip()]
    out.extend(line.strip() for line in lines[1:] if line.strip() and line[0] != "#")
    return "\n".join(out)


def _native_strings(block: object, category: str, item: str) -> np.ndarray:
    """One column of a natively parsed block as a numpy ``U`` array (``?`` / ``.`` kept)."""
    import ctypes as C

    from foldjet.data.structure._lib import ptr

    spans = block.spans(category, item)  # type: ignore[attr-defined]
    n = len(spans)
    if n == 0:
        return np.zeros(0, "U1")
    dll = _px_lib()
    buf = block._buf  # type: ignore[attr-defined]
    maxlen, nonascii, has_nl = C.c_int64(), C.c_int32(), C.c_int32()
    dll.fj_px_span_info(
        buf.address, ptr(spans), n, C.byref(maxlen), C.byref(nonascii), C.byref(has_nl)
    )
    if nonascii.value or has_nl.value:
        values = [
            C.string_at(
                buf.address + int(s["off"]), int(s["len"]) & 0x3FFFFFFF
            ).decode()
            for s in spans
        ]
        if has_nl.value:
            values = [_fix_text(v) if "\n" in v else v for v in values]
        return np.array(values)
    width = max(1, maxlen.value)
    out = np.empty(n, f"U{width}")
    dll.fj_px_span_ucs4(buf.address, ptr(spans), n, out.ctypes.data, width)
    return out


class CIFData:
    def __init__(self, array: object, dtype: object = None) -> None:
        self._array = _arrayfy(array)
        if np.issubdtype(self._array.dtype, np.object_):
            message = "Object arrays are not supported"
            raise ValueError(message)
        if dtype is not None:
            self._array = self._array.astype(dtype)

    @property
    def array(self) -> np.ndarray:
        return self._array

    def __len__(self) -> int:
        return len(self._array)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, type(self)) and np.array_equal(
            self._array, other._array
        )

    __hash__ = None  # type: ignore[assignment]


class CIFColumn:
    def __init__(self, data: object, mask: object = None) -> None:
        if not isinstance(data, CIFData):
            data = CIFData(data, str)
        if mask is None:
            mask = np.full(len(data), MaskValue.PRESENT, dtype=np.uint8)
            mask[data.array == "."] = MaskValue.INAPPLICABLE
            mask[data.array == "?"] = MaskValue.MISSING
            mask = None if np.all(mask == MaskValue.PRESENT) else CIFData(mask)
        else:
            if not isinstance(mask, CIFData):
                mask = CIFData(mask, np.uint8)
            if len(mask) != len(data):
                message = (
                    f"Data has length {len(data)}, but mask has length {len(mask)}"
                )
                raise IndexError(message)
        self._data = data
        self._mask = mask

    @property
    def data(self) -> CIFData:
        return self._data

    @property
    def mask(self) -> CIFData | None:
        return self._mask

    def as_item(self) -> str:
        if self._mask is None:
            return self._data.array.item()
        mask = self._mask.array.item()
        if mask == MaskValue.PRESENT:
            item = self._data.array.item()
            if isinstance(item, float):
                return f"{item:.3f}"
            return str(item)
        if mask == MaskValue.INAPPLICABLE:
            return "."
        return "?"

    def as_array(self, dtype: object = str, masked_value: object = None) -> np.ndarray:
        if self._mask is None:
            return self._data.array.astype(dtype, copy=False)
        if np.issubdtype(dtype, np.str_):
            if np.issubdtype(self._data.array.dtype, np.floating):
                array = np.array([f"{e:.3f}" for e in self._data.array], dtype=dtype)
            else:
                array = self._data.array.astype(dtype, copy=True)
            fill_inapplicable = "." if masked_value is None else masked_value
            fill_missing = "?" if masked_value is None else masked_value
            array[self._mask.array == MaskValue.INAPPLICABLE] = fill_inapplicable
            array[self._mask.array == MaskValue.MISSING] = fill_missing
            return array
        if masked_value is None:
            array = np.zeros(len(self._data), dtype=dtype)
        else:
            array = np.full(len(self._data), masked_value, dtype=dtype)
        present = self._mask.array == MaskValue.PRESENT
        array[present] = self._data.array[present].astype(dtype)
        return array

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, type(self))
            and self._data == other._data
            and self._mask == other._mask
        )

    __hash__ = None  # type: ignore[assignment]


def _escape(value: str) -> str:
    if "\n" in value or ("'" in value and '"' in value):
        return "\n;" + value + "\n;\n"
    if len(value) == 0:
        return "''"
    if value[0] == "_":
        return "'" + value + "'"
    if "'" in value:
        return '"' + value + '"'
    if '"' in value or " " in value or "\t" in value:
        return "'" + value + "'"
    return value


class CIFCategory(MutableMapping):
    """A CIF category: named columns, from a dict or lazily from a native C++ block."""

    def __init__(
        self,
        columns: dict | None = None,
        name: str | None = None,
        *,
        _native: tuple | None = None,
    ) -> None:
        self._name = name
        self._native = _native
        self._row_count: int | None = None
        if _native is not None:
            self._columns: dict[str, CIFColumn] = {}
        elif columns is None:
            self._columns = {}
        else:
            self._columns = {
                k: (c if isinstance(c, CIFColumn) else CIFColumn(c))
                for k, c in columns.items()
            }

    def _materialise(self) -> None:
        if self._native is not None:
            block, cat, items = self._native
            self._columns = {
                k: self._columns[k]
                if k in self._columns
                else CIFColumn(_native_strings(block, cat, k))
                for k in items
            }
            self._native = None

    @property
    def name(self) -> str | None:
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        self._name = name

    @property
    def row_count(self) -> int:
        if self._row_count is None:
            if self._native is not None:
                block, cat, _ = self._native
                self._row_count = block.nrows(cat)
            else:
                self._row_count = len(next(iter(self.values())))
        return self._row_count

    def __getitem__(self, key: str) -> CIFColumn:
        col = self._columns.get(key)
        if col is not None:
            return col
        if self._native is not None and key in self._native[2]:
            block, cat, _ = self._native
            col = CIFColumn(_native_strings(block, cat, key))
            self._columns[key] = col
            return col
        raise KeyError(key)

    def __setitem__(self, key: str, column: object) -> None:
        self._materialise()
        if not isinstance(column, CIFColumn):
            column = CIFColumn(column)
        self._columns[key] = column

    def __delitem__(self, key: str) -> None:
        self._materialise()
        if len(self._columns) == 1:
            message = "At least one column must remain"
            raise ValueError(message)
        del self._columns[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._native[2] if self._native is not None else self._columns)

    def __len__(self) -> int:
        return len(self._native[2]) if self._native is not None else len(self._columns)

    def __contains__(self, key: object) -> bool:
        if self._native is not None:
            return key in self._native[2]
        return key in self._columns

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, type(self)) or set(self.keys()) != set(other.keys()):
            return False
        return all(self[k] == other[k] for k in self.keys())

    __hash__ = None  # type: ignore[assignment]

    def serialize(self) -> str:
        if self._name is None:
            message = "Category name is required"
            raise ValueError(message)
        self._materialise()
        if not self._columns:
            message = "At least one column is required"
            raise ValueError(message)
        for column_name, column in self.items():
            if self._row_count is None:
                self._row_count = len(column)
            elif len(column) != self._row_count:
                message = (
                    f"All columns must have the same length, but '{column_name}' has length {len(column)}, "
                    f"while the first column has row_count {self._row_count}"
                )
                raise ValueError(message)
        if self._row_count == 0:
            message = "At least one row is required"
            raise ValueError(message)
        lines = (
            self._serialize_single()
            if self._row_count == 1
            else self._serialize_looped()
        )
        lines.append("")
        return "\n".join(lines)

    def _serialize_single(self) -> list[str]:
        keys = ["_" + self._name + "." + name for name in self.keys()]  # type: ignore[operator]
        req_len = max(len(key) for key in keys) + 3
        return [
            (key.ljust(req_len) + _escape(column.as_item())).strip()
            for key, column in zip(keys, self.values(), strict=True)
        ]

    def _serialize_looped(self) -> list[str]:
        from foldjet.data.structure.biotite_speed import (
            serialize_looped_native,
        )

        lines = serialize_looped_native(self)
        if lines is not None:
            return lines
        key_lines = ["_" + self._name + "." + key + " " for key in self.keys()]  # type: ignore[operator]
        arrays = [
            np.array([_escape(e) for e in column.as_array(str)])
            for column in self.values()
        ]
        widths = [a.dtype.itemsize // 4 + 1 for a in arrays]
        value_lines = []
        for i in range(self._row_count or 0):
            line = "".join(a[i].ljust(widths[j]) for j, a in enumerate(arrays))
            value_lines.append(line.strip())
        return ["loop_", *key_lines, *value_lines]


class CIFBlock(MutableMapping):
    def __init__(
        self, categories: dict | None = None, *, _native: object = None
    ) -> None:
        self._native = _native
        self._categories: dict[str, CIFCategory] = (
            {} if categories is None else categories
        )
        self._names: list[str] | None = (
            list(_native.categories()) if _native is not None else None
        )  # type: ignore[attr-defined]

    def _materialise(self) -> None:
        if self._names is not None:
            self._categories = {k: self[k] for k in self._names}
            self._names = None
            self._native = None

    def serialize(self) -> str:
        self._materialise()
        parts = []
        for name, category in self._categories.items():
            category.name = name
            parts.append(category.serialize())
            parts.append("#\n")
        return "".join(parts)

    def __getitem__(self, key: str) -> CIFCategory:
        cat = self._categories.get(key)
        if cat is not None:
            return cat
        if self._names is not None and key in self._names:
            cat = CIFCategory(
                None, key, _native=(self._native, key, self._native.items(key))
            )  # type: ignore[attr-defined]
            self._categories[key] = cat
            return cat
        raise KeyError(key)

    def __setitem__(self, key: str, category: CIFCategory) -> None:
        if not isinstance(category, CIFCategory):
            message = f"Expected 'CIFCategory', but got '{type(category).__name__}'"
            raise TypeError(message)
        if self._names is not None:
            self._materialise()
        category.name = key
        self._categories[key] = category

    def __delitem__(self, key: str) -> None:
        self._materialise()
        del self._categories[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._names if self._names is not None else self._categories)

    def __len__(self) -> int:
        return len(self._names) if self._names is not None else len(self._categories)

    def __contains__(self, key: object) -> bool:
        if self._names is not None:
            return key in self._names
        return key in self._categories

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, type(self)) or set(self.keys()) != set(other.keys()):
            return False
        return all(self[k] == other[k] for k in self.keys())

    __hash__ = None  # type: ignore[assignment]


class CIFFile(MutableMapping):
    def __init__(
        self, blocks: dict | None = None, *, _lazy: tuple | None = None
    ) -> None:
        self._blocks: dict[str, CIFBlock] = {} if blocks is None else blocks
        self._lazy = _lazy
        self._order: list[str] = []

    @property
    def lines(self) -> list[str]:
        return self.serialize().splitlines()

    @property
    def block(self) -> CIFBlock:
        if len(self) != 1:
            message = "There are multiple blocks in the file"
            raise ValueError(message)
        return self[next(iter(self))]

    @classmethod
    def read(cls, file: object) -> CIFFile:
        if isinstance(file, (str, bytes, os.PathLike)):
            with open(file) as handle:
                text = handle.read()
        else:
            if not hasattr(file, "read") or isinstance(file.read(0), bytes):
                message = "A file opened in 'text' mode is required"
                raise TypeError(message)
            text = file.read()
        return cls.deserialize(text)

    @classmethod
    def deserialize(cls, text: str) -> CIFFile:
        import ctypes as C

        from foldjet.data.structure._lib import lib, ptr
        from foldjet.data.structure.io import _Buffer

        buf = _Buffer(text.encode())
        count = (
            lib().fj_block_index(buf.address, buf.size, 1, None, None, 0)
            if buf.size
            else 0
        )
        starts = np.empty(count, np.uint64)
        lengths = np.empty(count, np.uint32)
        if count:
            lib().fj_block_index(
                buf.address, buf.size, 1, ptr(starts), ptr(lengths), count
            )
        names = [
            C.string_at(buf.address + int(s) + 5, int(n)).decode()
            for s, n in zip(starts, lengths, strict=True)
        ]
        out = cls({}, _lazy=(buf, {n: i for i, n in enumerate(names)}))
        out._order = names
        return out

    def serialize(self) -> str:
        parts = []
        for name in self:
            parts.append("data_" + name + "\n")
            parts.append("#\n")
            parts.append(self[name].serialize())
        parts.append("")
        return "".join(parts)

    def write(self, file: object) -> None:
        if isinstance(file, (str, bytes, os.PathLike)):
            with open(file, "w") as handle:
                handle.write(self.serialize())
        else:
            file.write(self.serialize())  # type: ignore[union-attr]

    def __getitem__(self, key: str) -> CIFBlock:
        block = self._blocks.get(key)
        if block is not None:
            return block
        if self._lazy is not None and key in self._lazy[1]:
            from foldjet.data.structure.io import read_cif_block

            buf, where = self._lazy
            block = CIFBlock(
                None, _native=read_cif_block(b"", block=where[key], buffer=buf)
            )
            self._blocks[key] = block
            return block
        raise KeyError(key)

    def __setitem__(self, key: str, block: CIFBlock) -> None:
        if not isinstance(block, CIFBlock):
            message = f"Expected 'CIFBlock', but got '{type(block).__name__}'"
            raise TypeError(message)
        self._blocks[key] = block

    def __delitem__(self, key: str) -> None:
        self._blocks.pop(key, None)
        if self._lazy is not None:
            self._lazy[1].pop(key, None)
            self._order.remove(key)

    def __iter__(self) -> Iterator[str]:
        if self._lazy is not None:
            yield from (n for n in self._order if n in self._lazy[1])
            yield from (n for n in self._blocks if n not in self._lazy[1])
        else:
            yield from self._blocks

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __contains__(self, key: object) -> bool:
        return key in self._blocks or (self._lazy is not None and key in self._lazy[1])
