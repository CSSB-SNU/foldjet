"""``gemmi.cif`` as BoltzGen uses it: documents, blocks, loops, tables; read on the native CIF reader.

A block is either *built* (items in Python lists: what ``Structure.make_mmcif_document`` returns and what
BoltzGen edits with ``init_loop`` / ``add_row`` / ``loop[i, j] = v``) or *read* from a file (columns are
decoded from the native reader on first use).  Values are the raw CIF text, quotes included, as in gemmi.
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = [
    "Block",
    "Document",
    "Loop",
    "Pair",
    "Table",
    "quote",
    "read",
    "read_string",
    "unquote",
]

_BARE_CHARS = frozenset(
    "!%&()*+,-./0123456789:<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ\\]^`abcdefghijklmnopqrstuvwxyz|~"
)


def quote(value: str) -> str:
    """``gemmi.cif.quote``: bare when every character is in gemmi's bare set, else ' ', " " or a text field."""
    if not value:
        return "''"
    if _BARE_CHARS.issuperset(value) and value not in ("?", "."):
        return value
    if "\n" in value or ("'" in value and '"' in value):
        return ";" + value + "\n;"
    if "'" in value:
        return '"' + value + '"'
    return "'" + value + "'"


def unquote(value: str) -> str:
    """``gemmi.cif.as_string``: the text of a raw value."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    if value.startswith(";") and value.endswith("\n;"):
        return value[1:-2]
    return value


def _category(tag: str) -> str:
    return tag.split(".", 1)[0]


class Pair:
    """A ``_tag value`` item."""

    __slots__ = ("tag", "value")

    def __init__(self, tag: str, value: str) -> None:
        self.tag = tag
        self.value = value


_TOKEN = re.compile(r"""'[^']*'(?=\s)|"[^"]*"(?=\s)|\S+""")


class Loop:
    """A ``loop_``: ``tags`` and a flat row-major ``values`` list.

    A loop built by the native formatter keeps its rows as one preformatted text block (``raw``) and only splits it
    into ``values`` if someone reads or edits the values.
    """

    __slots__ = ("_raw", "_values", "tags")

    def __init__(self, tags: list[str] | None = None) -> None:
        self.tags: list[str] = list(tags or [])
        self._values: list[str] = []
        self._raw: str | None = None

    @property
    def values(self) -> list[str]:
        if self._raw is not None:
            self._values = _TOKEN.findall(
                self._raw.replace("\n", " \n ").replace(" \n ", " ")
            )
            self._raw = None
        return self._values

    @values.setter
    def values(self, v: list[str]) -> None:
        self._raw = None
        self._values = v

    def set_raw(self, text: str) -> None:
        """Rows as preformatted text, one row per line, values separated by one space."""
        self._raw = text
        self._values = []

    @property
    def is_empty(self) -> bool:
        return self._raw is None and not self._values

    def width(self) -> int:
        return len(self.tags)

    def length(self) -> int:
        if self._raw is not None:
            return self._raw.count("\n")
        return len(self._values) // len(self.tags) if self.tags else 0

    def val(self, row: int, col: int) -> str:
        return self.values[row * len(self.tags) + col]

    def __getitem__(self, key: tuple[int, int]) -> str:
        row, col = key
        n = self.length()
        if row < 0:
            row += n
        if not 0 <= row < n or not 0 <= col < len(self.tags):
            raise IndexError("Loop index out of range")
        return self.values[row * len(self.tags) + col]

    def __setitem__(self, key: tuple[int, int], value: str) -> None:
        row, col = key
        n = self.length()
        if row < 0:
            row += n
        if not 0 <= row < n or not 0 <= col < len(self.tags):
            raise IndexError("Loop index out of range")
        self.values[row * len(self.tags) + col] = value

    def add_row(self, new_values: list[str], pos: int = -1) -> None:
        if len(new_values) != len(self.tags):
            raise ValueError("add_row(): wrong row length")
        if pos < 0:
            self.values.extend(new_values)
        else:
            at = pos * len(self.tags)
            self.values[at:at] = list(new_values)

    def add_columns(self, new_tags: list[str], value: str = ".") -> None:
        n = self.length()
        w = len(self.tags)
        vals = self.values
        rows = [vals[r * w : (r + 1) * w] + [value] * len(new_tags) for r in range(n)]
        self.tags += list(new_tags)
        self.values = [v for r in rows for v in r]

    def clear(self) -> None:
        self.values = []

    def set_all_values(self, columns: list[list[str]]) -> None:
        if len(columns) != len(self.tags):
            raise ValueError("set_all_values(): wrong number of columns")
        n = len(columns[0]) if columns else 0
        self.values = [columns[j][i] for i in range(n) for j in range(len(columns))]

    def find_tag(self, tag: str) -> int:
        low = tag.lower()
        for i, t in enumerate(self.tags):
            if t.lower() == low:
                return i
        return -1


class Item:
    """One block item: ``.pair`` or ``.loop`` is set."""

    __slots__ = ("loop", "pair", "raw")

    def __init__(
        self, pair: Pair | None = None, loop: Loop | None = None, raw: str | None = None
    ) -> None:
        self.raw = raw
        self.pair = pair
        self.loop = loop


class Row:
    """One row of a :class:`Table`."""

    __slots__ = ("_cols", "_i")

    def __init__(self, cols: list[list[str]], i: int) -> None:
        self._cols = cols
        self._i = i

    def __len__(self) -> int:
        return len(self._cols)

    def __getitem__(self, j: int) -> str:
        return self._cols[j][self._i]

    def str(self, j: int) -> str:
        return unquote(self._cols[j][self._i])

    def has(self, j: int) -> bool:
        return self._cols[j][self._i] not in (".", "?")

    def __iter__(self):
        return (c[self._i] for c in self._cols)

    def get(self, j: int, default: str = "") -> str:
        return self[j] if self.has(j) else default


class Table:
    """The rows ``Block.find`` returns (empty when a tag is missing)."""

    def __init__(self, cols: list[list[str]], prefix: str = "") -> None:
        self._cols = cols
        self.prefix_length = len(prefix)
        self._n = len(cols[0]) if cols else 0

    def __len__(self) -> int:
        return self._n

    def __bool__(self) -> bool:
        return self._n > 0

    def width(self) -> int:
        return len(self._cols)

    def __getitem__(self, i: int) -> Row:
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError("Table: row index out of range")
        return Row(self._cols, i)

    def __iter__(self):
        return (Row(self._cols, i) for i in range(self._n))

    def column(self, j: int) -> list[str]:
        return self._cols[j]

    def find_row(self, s: str) -> Row:
        for i in range(self._n):
            if unquote(self._cols[0][i]) == s:
                return Row(self._cols, i)
        raise KeyError(s)


class Block:
    """A data block."""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self._items: list[Item] = []

    # ---- items
    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: int) -> Item:
        return self._items[i]

    def __iter__(self):
        return iter(self._items)

    def _find_item(self, tag: str) -> int:
        low = tag.lower()
        for i, it in enumerate(self._items):
            if it.pair is not None:
                if it.pair.tag.lower() == low:
                    return i
            elif it.loop is not None:
                for t in it.loop.tags:
                    if t.lower() == low:
                        return i
        return -1

    def get_index(self, tag: str) -> int:
        return self._find_item(tag)

    def set_pair(self, tag: str, value: str) -> None:
        i = self._find_item(tag)
        if i >= 0 and self._items[i].pair is not None:
            self._items[i].pair.value = value
        else:
            self._items.append(Item(pair=Pair(tag, value)))

    def find_value(self, tag: str) -> str | None:
        i = self._find_item(tag)
        if i < 0:
            return None
        it = self._items[i]
        if it.pair is not None:
            return it.pair.value
        loop = it.loop
        return (
            loop.values[loop.find_tag(tag) :: len(loop.tags)][0]
            if loop.length()
            else None
        )

    def find_values(self, tag: str) -> list[str]:
        i = self._find_item(tag)
        if i < 0:
            return []
        it = self._items[i]
        if it.pair is not None:
            return [it.pair.value]
        loop = it.loop
        return loop.values[loop.find_tag(tag) :: len(loop.tags)]

    def init_loop(self, prefix: str, tags: list[str]) -> Loop:
        full = [prefix + t for t in tags]
        i = self._find_item(full[0]) if full else -1
        if i >= 0 and self._items[i].loop is not None:
            self._items[i].loop.tags = full
            self._items[i].loop.values = []
            return self._items[i].loop
        loop = Loop(full)
        self._items.append(Item(loop=loop))
        return loop

    def init_pairs(self, prefix: str, pairs: dict[str, str]) -> None:
        for k, v in pairs.items():
            self.set_pair(prefix + k, v)

    def _columns(self, tags: list[str]) -> list[list[str]] | None:
        """Raw value columns of tags that live in one loop (or in pairs of one category)."""
        i = self._find_item(tags[0])
        if i < 0:
            return None
        it = self._items[i]
        if it.pair is not None:
            cols = []
            for t in tags:
                j = self._find_item(t)
                if j < 0 or self._items[j].pair is None:
                    return None
                cols.append([self._items[j].pair.value])
            return cols
        loop = it.loop
        idx = [loop.find_tag(t) for t in tags]
        if min(idx) < 0:
            return None
        w = len(loop.tags)
        return [loop.values[k::w] for k in idx]

    def find(self, *args) -> Table:
        """``find(tags)`` or ``find(prefix, tags)``; an empty table when absent."""
        if len(args) == 2:
            prefix, tags = args
            full = [prefix + t for t in tags]
        else:
            prefix, full = "", list(args[0])
        if not full:
            return Table([], prefix)
        cols = self._columns(full)
        return Table(cols if cols is not None else [], prefix)

    def find_loop(self, tag: str):
        i = self._find_item(tag)
        if i < 0 or self._items[i].loop is None:
            return None
        loop = self._items[i].loop
        return loop.values[loop.find_tag(tag) :: len(loop.tags)]

    def has_tag(self, tag: str) -> bool:
        return self._find_item(tag) >= 0

    # ---- output
    def as_string(self) -> str:
        out: list[str] = [f"data_{self.name}\n"]
        _write_items(self._items, out)
        return "".join(out)


def _write_items(items: list[Item], out: list[str]) -> None:
    prev_cat: str | None = None
    prev_was_pair = False
    for it in items:
        if it.raw is not None:
            out.append(it.raw)
            continue
        if it.pair is not None:
            cat = _category(it.pair.tag)
            if prev_cat is not None and not (prev_was_pair and cat == prev_cat):
                out.append("\n")
            out.append(f"{it.pair.tag} {it.pair.value}\n")
            prev_cat, prev_was_pair = cat, True
        else:
            loop = it.loop
            if loop.is_empty:
                out.append("\n")
                prev_cat, prev_was_pair = None, False
                continue
            out.append("\nloop_\n")
            for t in loop.tags:
                out.append(t + "\n")
            if loop._raw is not None:
                out.append(loop._raw)
            else:
                w = len(loop.tags)
                vals = loop._values
                for r in range(0, len(vals), w):
                    out.append(" ".join(vals[r : r + w]) + "\n")
            prev_cat, prev_was_pair = None, False


class Document:
    """A list of blocks."""

    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self.source = ""

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, i):
        if isinstance(i, str):
            for b in self.blocks:
                if b.name == i:
                    return b
            raise KeyError(i)
        return self.blocks[i]

    def __iter__(self):
        return iter(self.blocks)

    def sole_block(self) -> Block:
        if len(self.blocks) != 1:
            raise ValueError(f"Expected single block, got {len(self.blocks)}")
        return self.blocks[0]

    def find_block(self, name: str) -> Block | None:
        for b in self.blocks:
            if b.name == name:
                return b
        return None

    def add_new_block(self, name: str, pos: int = -1) -> Block:
        b = Block(name)
        if pos < 0:
            self.blocks.append(b)
        else:
            self.blocks.insert(pos, b)
        return b

    def as_string(self, options=None) -> str:
        return "".join(b.as_string() for b in self.blocks)

    def write_file(self, path: str, options=None) -> None:
        Path(path).write_text(self.as_string())


# ----------------------------------------------------------------------------- reading
_BARE = re.compile(r"^[^\s'\"#$_;\[\]][^\s]*$")


def _raw(text: str) -> str:
    """Re-quote a decoded value so that ``unquote`` gives the text back (the reader strips quotes)."""
    if (
        text
        and "\n" not in text
        and not any(c in text for c in " \t")
        and text[0] not in "'\"_#$;[]"
    ):
        return text
    if "\n" in text:
        return "\n;" + text + "\n;"
    if text == "":
        return "''"
    return ("'" + text + "'") if "'" not in text else ('"' + text + '"')


class NativeBlock(Block):
    """A block backed by the native reader: a column is decoded when it is first asked for."""

    def __init__(self, native, name: str) -> None:
        super().__init__(name)
        self._native = native
        self._cats = native.categories()
        self._lower = {c.lower(): c for c in self._cats}
        self._items: dict[
            str, dict[str, str]
        ] = {}  # category (lower) -> {item (lower): item}
        self._col_cache: dict[tuple[str, str], list[str]] = {}

    def category_items(self, category: str) -> dict[str, str] | None:
        """``{lower item name: item name}`` of a category, or None when it is absent."""
        key = category.lower().lstrip("_")
        got = self._items.get(key)
        if got is None:
            real = self._lower.get(key)
            if real is None:
                return None
            got = self._items[key] = {n.lower(): n for n in self._native.items(real)}
        return got

    def raw_column(self, category: str, item: str) -> list[str] | None:
        """Raw values of ``category.item`` (strings re-quoted as in gemmi), or None when absent."""
        key = (category.lower().lstrip("_"), item.lower())
        got = self._col_cache.get(key)
        if got is None:
            items = self.category_items(key[0])
            if items is None or key[1] not in items:
                return None
            got = [
                _raw(s)
                for s in column_strings(
                    self._native, self._lower[key[0]], items[key[1]]
                )
            ]
            self._col_cache[key] = got
        return got

    def _split(self, tag: str) -> tuple[str, str]:
        cat, _, item = tag.lstrip("_").partition(".")
        return cat, item

    def _find_item(self, tag: str) -> int:
        cat, item = self._split(tag)
        items = self.category_items(cat)
        if items is None or item.lower() not in items:
            return -1
        return self._cats.index(self._lower[cat.lower()])

    def __len__(self) -> int:
        return len(self._cats)

    def _columns(self, tags: list[str]) -> list[list[str]] | None:
        cat0, _ = self._split(tags[0])
        out = []
        for t in tags:
            c, item = self._split(t)
            if c.lower() != cat0.lower():
                return None
            col = self.raw_column(c, item)
            if col is None:
                return None
            out.append(col)
        return out

    def find_value(self, tag: str) -> str | None:
        cols = self._columns([tag])
        return cols[0][0] if cols and cols[0] else None

    def find_values(self, tag: str) -> list[str]:
        cols = self._columns([tag])
        return cols[0] if cols else []

    def as_string(self) -> str:
        raise NotImplementedError(
            "bg_compat: gemmi.cif.Document.as_string() of a document read from a file is not implemented "
            "(BoltzGen only writes documents built by Structure.make_mmcif_document)"
        )


def read(path: str) -> Document:
    """``gemmi.cif.read``: first block parsed natively (``.gz`` handled by the reader)."""
    from foldjet.data.structure.io import read_cif_block

    native = read_cif_block(str(path))
    doc = Document()
    doc.source = str(path)
    doc.blocks.append(NativeBlock(native, native.name))
    return doc


def read_string(text: str) -> Document:
    from foldjet.data.structure.io import read_cif_block

    native = read_cif_block(text.encode())
    doc = Document()
    doc.blocks.append(NativeBlock(native, native.name))
    return doc


def column_strings(native, category: str, item: str):
    """Decoded text of one column of a native block, interned correctly (see ``fjstruct_bg.cpp``)."""
    from foldjet.data.structure.bg_native import intern_spans

    ids, table = intern_spans(native._buf.address, native.spans(category, item))
    if not table:
        return []
    import numpy as np

    return np.array(table, dtype=object)[ids].tolist()
