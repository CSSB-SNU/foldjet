"""Read and write mmCIF / PDB atom tables with the native library.

``read_cif`` / ``read_pdb`` return an :class:`~foldjet.data.structure.table.AtomTable` with the
values ``biotite.structure.io.{pdbx,pdb}.get_structure(model=1, extra_fields=["occupancy"])``
gives (author chain / residue numbering, first altloc of each residue); ``write_cif`` /
``write_pdb`` format the rows in C++.
"""

from __future__ import annotations

import ctypes as C
import gzip
import mmap
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from foldjet.data.structure._lib import SPAN, lib, ptr
from foldjet.data.structure.table import AtomTable

__all__ = [
    "CifBlock",
    "read_cif",
    "read_pdb",
    "read_structure_file",
    "write_cif",
    "write_pdb",
]

_NULLS = {"", ".", "?", " "}


# --------------------------------------------------------------------------- buffers
class _Buffer:
    """Bytes of a file as one contiguous region: an mmap, or the inflated text of a .gz."""

    def __init__(self, source: str | Path | bytes | bytearray) -> None:
        self._keep: object
        if isinstance(source, (bytes, bytearray)):
            self._keep = bytes(source)
            self.array = np.frombuffer(self._keep, np.uint8)
        else:
            path = Path(source)
            if path.suffix == ".gz":
                with gzip.open(path, "rb") as handle:
                    self._keep = handle.read()
                self.array = np.frombuffer(self._keep, np.uint8)
            else:
                with open(path, "rb") as handle:
                    size = path.stat().st_size
                    if size == 0:
                        self._keep = b""
                        self.array = np.frombuffer(b"", np.uint8)
                    else:
                        self._keep = mmap.mmap(
                            handle.fileno(), 0, access=mmap.ACCESS_READ
                        )
                        self.array = np.frombuffer(self._keep, np.uint8)
        self.size = len(self.array)
        self.address = self.array.ctypes.data if self.size else 0


def _view_spans(address: int, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, SPAN)
    raw = (C.c_char * (8 * n)).from_address(address)
    return np.frombuffer(raw, SPAN).copy()


def _intern(buf: _Buffer, spans: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """``(ids, strings)``: ids int32 in first-occurrence order, strings the distinct texts."""
    n = len(spans)
    ids = np.empty(n, np.int32)
    if n == 0:
        return ids, []
    handle = lib().fj_span_intern(buf.address, ptr(spans), n, ptr(ids))
    count = lib().fj_intern_count(handle)
    strings = []
    length = C.c_size_t()
    for i in range(count):
        address = lib().fj_intern_str(handle, i, C.byref(length))
        strings.append(C.string_at(address, length.value).decode("utf-8", "replace"))
    lib().fj_intern_free(handle)
    return ids, strings


def _strings(
    ids: np.ndarray, table: list[str], *, null_to: str | None = None
) -> np.ndarray:
    """A numpy ``U`` array from interned ids; texts in ``?`` / ``.`` become ``null_to``."""
    if null_to is not None:
        table = [null_to if s in ("?", ".") else s for s in table]
    if not table:
        return np.zeros(len(ids), "U1")
    return np.array(table)[ids]


def _f64(
    buf: _Buffer, spans: np.ndarray, *, null: float = np.nan, bad: float | None = None
) -> np.ndarray:
    out = np.empty(len(spans), np.float64)
    nbad = lib().fj_span_f64(
        buf.address,
        ptr(spans),
        len(spans),
        ptr(out),
        null,
        np.nan if bad is None else bad,
    )
    if nbad and bad is None:
        message = f"{nbad} values are not numbers"
        raise ValueError(message)
    return out


def _f32(
    buf: _Buffer, spans: np.ndarray, *, null: float = np.nan, bad: float | None = None
) -> np.ndarray:
    out = np.empty(len(spans), np.float32)
    nbad = lib().fj_span_f32(
        buf.address,
        ptr(spans),
        len(spans),
        ptr(out),
        null,
        np.nan if bad is None else bad,
    )
    if nbad and bad is None:
        message = f"{nbad} values are not numbers"
        raise ValueError(message)
    return out


def _i32(buf: _Buffer, spans: np.ndarray, *, null: int = -1) -> np.ndarray:
    out = np.empty(len(spans), np.int32)
    nbad = lib().fj_span_i32(buf.address, ptr(spans), len(spans), ptr(out), null, null)
    if nbad:
        message = f"{nbad} values are not integers"
        raise ValueError(message)
    return out


# ------------------------------------------------------------------------ CIF blocks
@dataclass
class CifBlock:
    """One data block's categories, columns as spans; strings are made on request."""

    _buf: _Buffer
    _handle: int
    name: str

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            lib().fj_free(self._handle)
            self._handle = 0

    def categories(self) -> list[str]:
        """Category names found (without the leading underscore)."""
        d = lib()
        return [
            d.fj_res_cat_name(self._handle, i).decode()
            for i in range(d.fj_res_ncats(self._handle))
        ]

    def _find(self, category: str) -> int:
        memo = self.__dict__.setdefault("_find_memo", {})
        hit = memo.get(category)
        if hit is None:
            hit = memo[category] = lib().fj_res_cat_find(
                self._handle, category.encode()
            )
        return hit

    def _index(self, category: str) -> dict[str, int]:
        memo = self.__dict__.setdefault("_index_memo", {})
        hit = memo.get(category)
        if hit is None:
            hit = memo[category] = {
                x.lower(): i for i, x in enumerate(self.items(category))
            }
        return hit

    def __contains__(self, category: str) -> bool:
        return self._find(category) >= 0

    def items(self, category: str) -> list[str]:
        """Item names of a category."""
        memo = self.__dict__.setdefault("_items_memo", {})
        hit = memo.get(category)
        if hit is not None:
            return list(hit)
        d = lib()
        c = self._find(category)
        if c < 0:
            raise KeyError(category)
        memo[category] = [
            d.fj_res_item_name(self._handle, c, i).decode()
            for i in range(d.fj_res_nitems(self._handle, c))
        ]
        return list(memo[category])

    def nrows(self, category: str) -> int:
        """Row count of a category."""
        c = self._find(category)
        if c < 0:
            raise KeyError(category)
        return int(lib().fj_res_nrows(self._handle, c))

    def spans(self, category: str, item: str) -> np.ndarray:
        """Raw ``(offset, length)`` spans of one column."""
        d = lib()
        c = self._find(category)
        if c < 0:
            raise KeyError(category)
        i = self._index(category)[item.lower()]
        n = C.c_size_t()
        address = d.fj_res_col(self._handle, c, i, C.byref(n))
        return _view_spans(address, n.value)

    def has(self, category: str, item: str) -> bool:
        """Whether the category has the item."""
        return category in self and item.lower() in self._index(category)

    def _column_ids(self, category: str, item: str) -> tuple[np.ndarray, list[str]]:
        """``(ids, distinct strings)`` of one column in a single native call."""
        d = lib()
        memo = self.__dict__.setdefault("_cat_memo", {})
        hit = memo.get(category)
        if hit is None:
            c = self._find(category)
            if c < 0:
                raise KeyError(category)
            hit = memo[category] = (
                c,
                {x.lower(): i for i, x in enumerate(self.items(category))},
                int(d.fj_res_nrows(self._handle, c)),
            )
        c, index, n = hit
        ids = np.empty(n, np.int32)
        count, blen = self.__dict__.setdefault("_cnt", (C.c_size_t(), C.c_size_t()))
        blob = d.fj_col_strings(
            self._handle,
            self._buf.address,
            c,
            index[item.lower()],
            ptr(ids),
            n,
            C.byref(count),
            C.byref(blen),
        )
        if not blob:
            raise ValueError(f"column {category}.{item} longer than its category")
        if n == 0 or count.value == 0:
            return ids, []
        return ids, C.string_at(blob, blen.value).decode("utf-8", "replace").split("\0")

    def strings(
        self, category: str, item: str, *, null_to: str | None = None
    ) -> np.ndarray:
        """The column as a numpy ``U`` array (``?`` / ``.`` kept unless ``null_to``)."""
        if (
            category == "atom_site"
        ):  # the atom columns become the annotations of the atoms (writable): never shared
            return _strings(*self._column_ids(category, item), null_to=null_to)
        memo = self.__dict__.setdefault(
            "_strings_memo", {}
        )  # the other categories are read by several steps: read once, read-only
        key = (category, item, null_to)
        out = memo.get(key)
        if out is None:
            out = memo[key] = _strings(
                *self._column_ids(category, item), null_to=null_to
            )
            out.flags.writeable = False
        return out

    def floats(self, category: str, item: str) -> np.ndarray:
        """The column as float64 (``?`` / ``.`` are NaN)."""
        spans = self.spans(category, item)
        out = np.empty(len(spans), np.float64)
        lib().fj_span_f64(
            self._buf.address, ptr(spans), len(spans), ptr(out), np.nan, np.nan
        )
        return out

    def ints(self, category: str, item: str, *, null: int = -1) -> np.ndarray:
        """The column as int32."""
        return _i32(self._buf, self.spans(category, item), null=null)

    def text(self, category: str, item: str, row: int = 0) -> str:
        """One value as text (``?`` stays ``?``); text fields keep their inner newlines."""
        span = self.spans(category, item)[row]
        return C.string_at(
            self._buf.address + int(span["off"]), int(span["len"]) & 0x3FFFFFFF
        ).decode()


def read_cif_block(
    source: str | Path | bytes,
    spec: str = "",
    *,
    block: int = 0,
    buffer: _Buffer | None = None,
) -> CifBlock:
    """Parse one data block; ``spec`` = ``"cat:item,item;cat2"`` limits what is kept ("" = all)."""
    buf = buffer or _Buffer(source)
    handle = lib().fj_cif_read(buf.address, buf.size, spec.encode(), block, 1)
    name = lib().fj_res_block_name(handle).decode()
    return CifBlock(buf, handle, name)


# ------------------------------------------------------------------------- reading
_ATOM_SITE = (
    "group_PDB,id,type_symbol,label_atom_id,auth_atom_id,label_alt_id,label_comp_id,auth_comp_id,"
    "label_asym_id,auth_asym_id,label_seq_id,auth_seq_id,pdbx_PDB_ins_code,Cartn_x,Cartn_y,Cartn_z,"
    "occupancy,B_iso_or_equiv,pdbx_PDB_model_num"
)


def _threads(threads: int | None) -> int:
    if threads is None:
        threads = _DEFAULT_THREADS
    return max(int(threads), 1)


def _default_threads() -> int:
    import os

    from foldjet.config import get_config

    threads = get_config().io.threads
    if threads is not None:
        return max(threads, 1)
    try:
        return max(min(len(os.sched_getaffinity(0)), 16), 1)
    except (AttributeError, OSError):
        return 1


_DEFAULT_THREADS = _default_threads()


def _fast_read(
    kind: int,
    path: str | None,
    raw: bytes | None,
    threads: int | None,
    model: int,
    author: bool,
    first: bool,
) -> AtomTable | None:
    """One native scan + one native fill into numpy-owned columns; None when the general path is needed."""
    d = lib()
    status = C.c_int(1)
    handle = d.fj_fast_read(
        None if path is None else path.encode(),
        raw,
        0 if raw is None else len(raw),
        kind,
        _threads(threads),
        model,
        int(author),
        int(first),
        C.byref(status),
    )
    if status.value or not handle:
        if handle:
            d.fj_fast_free(handle)
        return None
    try:
        info = np.empty(8, np.int64)
        d.fj_fast_info(handle, info.ctypes.data)
        n, we, wa, wr, wc, wi = (int(v) for v in info[:6])
        coord = np.empty((n, 3), np.float32)
        elem = np.empty(n, f"<U{we}")
        atom = np.empty(n, f"<U{wa}")
        resn = np.empty(n, f"<U{wr}")
        chain = np.empty(n, f"<U{wc}")
        ins = np.empty(n, f"<U{wi}")
        resid = np.empty(n, np.int32)
        hetero = np.empty(n, np.bool_)
        occ = np.empty(n, np.float64)
        bfac = np.empty(n, np.float64)
        outs = np.array(
            [
                a.ctypes.data
                for a in (coord, elem, atom, resn, chain, ins, resid, hetero, occ, bfac)
            ],
            np.uintp,
        )
        if d.fj_fast_fill(handle, outs.ctypes.data, _threads(threads)):
            return None
    finally:
        d.fj_fast_free(handle)
    return AtomTable(
        coord=coord,
        chain_id=chain,
        res_id=resid,
        ins_code=ins,
        res_name=resn,
        atom_name=atom,
        element=elem,
        hetero=hetero,
        occupancy=occ,
        b_factor=bfac,
    )


def read_cif(
    path: str | Path,
    *,
    model: int = 1,
    altloc: str = "first",
    use_author_fields: bool = True,
    threads: int | None = None,
) -> AtomTable:
    """The ``atom_site`` rows of one model (author fields; first altloc of each residue).

    One native call scans the file with ``threads`` workers and one fills the numpy columns; a
    file the fast path does not take (``.gz``, text fields, odd rows, non-ASCII) goes through
    :func:`_read_cif_general`, which returns the same table.
    """
    if altloc in ("first", "all") and not str(path).endswith(".gz"):
        table = _fast_read(
            0, str(path), None, threads, model, use_author_fields, altloc == "first"
        )
        if table is not None:
            return table
    return _read_cif_general(
        path, model=model, altloc=altloc, use_author_fields=use_author_fields
    )


def _read_cif_general(
    path: str | Path,
    *,
    model: int = 1,
    altloc: str = "first",
    use_author_fields: bool = True,
) -> AtomTable:
    blk = read_cif_block(path, f"atom_site:{_ATOM_SITE}")
    buf = blk._buf
    if "atom_site" not in blk:
        message = f"{path}: no atom_site category"
        raise ValueError(message)

    def pick(a: str, b: str) -> str:
        have = blk.has("atom_site", a)
        return a if have else b

    pre, alt = ("auth", "label") if use_author_fields else ("label", "auth")
    sp = {
        "chain": blk.spans("atom_site", pick(f"{pre}_asym_id", f"{alt}_asym_id")),
        "resname": blk.spans("atom_site", pick(f"{pre}_comp_id", f"{alt}_comp_id")),
        "atom": blk.spans("atom_site", pick(f"{pre}_atom_id", f"{alt}_atom_id")),
        "resid": blk.spans("atom_site", pick(f"{pre}_seq_id", f"{alt}_seq_id")),
        "group": blk.spans("atom_site", "group_PDB"),
        "elem": blk.spans("atom_site", "type_symbol"),
        "x": blk.spans("atom_site", "Cartn_x"),
        "y": blk.spans("atom_site", "Cartn_y"),
        "z": blk.spans("atom_site", "Cartn_z"),
    }
    n = len(sp["x"])
    sp["ins"] = (
        blk.spans("atom_site", "pdbx_PDB_ins_code")
        if blk.has("atom_site", "pdbx_PDB_ins_code")
        else None
    )
    sp["alt"] = (
        blk.spans("atom_site", "label_alt_id")
        if blk.has("atom_site", "label_alt_id")
        else None
    )
    sp["occ"] = (
        blk.spans("atom_site", "occupancy")
        if blk.has("atom_site", "occupancy")
        else None
    )
    sp["bfac"] = (
        blk.spans("atom_site", "B_iso_or_equiv")
        if blk.has("atom_site", "B_iso_or_equiv")
        else None
    )
    models = (
        _i32(buf, blk.spans("atom_site", "pdbx_PDB_model_num"), null=1)
        if blk.has("atom_site", "pdbx_PDB_model_num")
        else np.ones(n, np.int32)
    )

    window = slice(0, n)
    uniq, first = np.unique(models, return_index=True)
    if model != 1 or len(uniq) > 1:
        count = len(uniq)
        wanted = count + model + 1 if model < 0 else model
        if wanted < 1 or wanted > count:
            message = f"the file has {count} models, model {model} does not exist"
            raise ValueError(message)
        starts = np.append(np.sort(first), n)
        window = slice(int(starts[wanted - 1]), int(starts[wanted]))
    for key, value in sp.items():
        if value is not None:
            sp[key] = value[window]
    n = window.stop - window.start

    return _assemble(buf, sp, n, altloc=altloc, hetero_from_len=False)


def _assemble(
    buf: _Buffer, sp: dict, n: int, *, altloc: str, hetero_from_len: bool
) -> AtomTable:
    chain_ids, chain_tab = _intern(buf, sp["chain"])
    name_ids, name_tab = _intern(buf, sp["atom"])
    resn_ids, resn_tab = _intern(buf, sp["resname"])
    elem_ids, elem_tab = _intern(buf, sp["elem"])
    res_id = _i32(buf, sp["resid"], null=-1)
    if sp["ins"] is not None:
        ins_ids, ins_tab = _intern(buf, sp["ins"])
    else:
        ins_ids, ins_tab = np.zeros(n, np.int32), [""]
    ins_arr_tab = ["" if s in ("?", ".") else s for s in ins_tab]
    canon = np.array([ins_arr_tab.index(s) for s in ins_arr_tab], np.int32)
    ins_codes = canon[ins_ids] if len(ins_ids) else ins_ids

    if hetero_from_len:
        hetero = (sp["group"]["len"] & 0x3FFFFFFF) == 6
    else:
        g_ids, g_tab = _intern(buf, sp["group"])
        hetero = (
            (np.array(g_tab) == "HETATM")[g_ids] if len(g_ids) else np.zeros(0, bool)
        )

    coord = np.stack(
        [_f32(buf, sp["x"]), _f32(buf, sp["y"]), _f32(buf, sp["z"])], axis=1
    )
    occ = (
        _f64(buf, sp["occ"], null=1.0, bad=1.0) if sp["occ"] is not None else np.ones(n)
    )
    bfac = (
        _f64(buf, sp["bfac"], null=0.0, bad=0.0)
        if sp["bfac"] is not None
        else np.zeros(n)
    )

    keep = None
    if altloc == "first" and sp["alt"] is not None and n:
        alt_ids, alt_tab = _intern(buf, sp["alt"])
        is_null = np.array([s in _NULLS for s in alt_tab], np.uint8)
        if not is_null.all():
            is_alnum = np.array([s.isalnum() for s in alt_tab], np.uint8)
            keep = np.empty(n, np.uint8)
            args = [
                np.ascontiguousarray(a, np.int32)
                for a in (chain_ids, res_id, ins_codes, resn_ids, alt_ids)
            ]
            lib().fj_first_altloc(
                n, *(ptr(a) for a in args), ptr(is_null), ptr(is_alnum), ptr(keep)
            )
            keep = keep.astype(bool)

    table = AtomTable(
        coord=coord,
        chain_id=_strings(chain_ids, chain_tab),
        res_id=res_id,
        ins_code=np.array(ins_arr_tab)[ins_codes]
        if len(ins_codes)
        else np.zeros(0, "U1"),
        res_name=_strings(resn_ids, resn_tab),
        atom_name=_strings(name_ids, name_tab),
        element=_strings(elem_ids, elem_tab),
        hetero=hetero,
        occupancy=occ,
        b_factor=bfac,
    )
    return table[keep] if keep is not None and not keep.all() else table


def read_pdb(
    path: str | Path, *, altloc: str = "first", threads: int | None = None
) -> AtomTable:
    """The ATOM / HETATM records of the first model (same one-call path as :func:`read_cif`)."""
    if altloc in ("first", "all") and not str(path).endswith(".gz"):
        table = _fast_read(1, str(path), None, threads, 1, True, altloc == "first")
        if table is not None:
            return table
    return _read_pdb_general(path, altloc=altloc)


def _read_pdb_general(path: str | Path, *, altloc: str = "first") -> AtomTable:
    buf = _Buffer(path)
    handle = lib().fj_pdb_read(buf.address, buf.size, 0)
    try:
        n = int(lib().fj_pdb_rows(handle))

        def col(i: int) -> np.ndarray:
            return _view_spans(lib().fj_pdb_col(handle, i), n)

        sp = {
            "group": col(0),
            "atom": col(2),
            "alt": col(3),
            "resname": col(4),
            "chain": col(5),
            "resid": col(6),
            "ins": col(7),
            "x": col(8),
            "y": col(9),
            "z": col(10),
            "occ": col(11),
            "bfac": col(12),
            "elem": col(13),
        }
    finally:
        lib().fj_free(handle)
    return _assemble(buf, sp, n, altloc=altloc, hetero_from_len=True)


def read_structure_file(path: str | Path, *, altloc: str = "first") -> AtomTable:
    """``.pdb`` / ``.cif`` / ``.mmcif`` (optionally ``.gz``) by suffix; first model."""
    path = Path(path)
    suffixes = [s.lower() for s in path.suffixes if s != ".gz"]
    suffix = suffixes[-1] if suffixes else ""
    if suffix in (".pdb", ".ent"):
        return read_pdb(path, altloc=altloc)
    if suffix in (".cif", ".mmcif"):
        return read_cif(path, altloc=altloc)
    message = f"{path.name}: expected a .pdb, .cif or .mmcif file"
    raise ValueError(message)


# ------------------------------------------------------------------------- writing
def _factorize(
    values: np.ndarray, memo: dict | None = None
) -> tuple[np.ndarray, list[str]]:
    """``(ids int32, distinct strings)`` in first-occurrence order (native hash, no sort)."""
    values = np.asarray(values)
    key = id(values)
    if memo is not None and key in memo:
        return memo[key]
    if values.dtype.kind != "U":
        values = values.astype(str)
    n = len(values)
    if n == 0:
        return np.zeros(0, np.int32), [""]
    width = values.dtype.itemsize // 4
    ids = np.empty(n, np.int32)
    first = np.empty(n, np.int64)
    codes = np.ascontiguousarray(values).view("<u4").reshape(n, width)
    if width <= 8 and int(codes.max()) < 256:
        packed = np.zeros(n, np.uint64)
        for j in range(width):
            packed |= codes[:, j].astype(np.uint64) << np.uint64(8 * j)
        count = lib().fj_factorize_u64(ptr(packed), n, ptr(ids), ptr(first))
        result = (ids, [str(s) for s in values[first[:count]]])
    else:  # long or non-ASCII strings: sort-based
        _uniq, index, inverse = np.unique(
            values, return_index=True, return_inverse=True
        )
        order = np.argsort(np.argsort(index))
        result = (
            order[inverse.reshape(-1)].astype(np.int32),
            [str(s) for s in values[np.sort(index)]],
        )
    if memo is not None:
        memo[key] = result
    return result


def cif_token(text: str) -> str:
    """``text`` as one CIF value token (quoted when it has to be)."""
    if text == "":
        return "?"
    needs = (
        text[0] in "_#$'\"[];"
        or any(c in text for c in " \t\r\n")
        or text in (".", "?")
        or text.lower().startswith(("data_", "loop_", "save_", "global_", "stop_"))
    )
    if not needs:
        return text
    if "'" not in text:
        return f"'{text}'"
    if '"' not in text:
        return f'"{text}"'
    return f"\n;{text}\n;"


class _Table:
    """A string table for the row formatter: preformatted tokens + offsets."""

    def __init__(self, tokens: list[str]) -> None:
        encoded = [t.encode() for t in tokens]
        self.blob = np.frombuffer(b"".join(encoded) or b"\0", np.uint8)
        self.offsets = np.zeros(len(encoded) + 1, np.uint32)
        np.cumsum([len(e) for e in encoded], out=self.offsets[1:])
        self.longest = max((len(e) for e in encoded), default=0)


class _FJCol(C.Structure):
    _fields_ = (
        ("kind", C.c_int),
        ("decimals", C.c_int),
        ("data", C.c_void_p),
        ("offsets", C.c_void_p),
        ("blob", C.c_void_p),
    )


def _rows(columns: list[tuple], n: int, memo: dict | None = None) -> bytes:
    """Format ``n`` rows.  Columns are ``("s", values, null_token)``, ``("i", int32)``,
    ``("f", float32, decimals)``, ``("c", token)``.
    """
    cols = (_FJCol * len(columns))()
    keep = []
    width = 1
    for k, spec in enumerate(columns):
        kind = spec[0]
        if kind == "s":
            ids, table = _factorize(spec[1], memo)
            tokens = [cif_token(t) if t != "" else spec[2] for t in table]
            tab = _Table(tokens)
            ids = np.ascontiguousarray(ids, np.int32)
            keep += [tab, ids]
            cols[k] = _FJCol(0, 0, ptr(ids), ptr(tab.offsets), ptr(tab.blob))
            width += tab.longest + 1
        elif kind == "i":
            arr = np.ascontiguousarray(spec[1], np.int32)
            keep.append(arr)
            cols[k] = _FJCol(1, 0, ptr(arr), None, None)
            width += 12
        elif kind == "f":
            arr = np.ascontiguousarray(spec[1], np.float32)
            keep.append(arr)
            cols[k] = _FJCol(2, spec[2], ptr(arr), None, None)
            width += 24
        elif kind == "d":
            arr = np.ascontiguousarray(spec[1], np.float64)
            keep.append(arr)
            cols[k] = _FJCol(4, spec[2], ptr(arr), None, None)
            width += 32
        else:
            tab = _Table([spec[1]])
            keep.append(tab)
            cols[k] = _FJCol(3, 0, None, ptr(tab.offsets), ptr(tab.blob))
            width += tab.longest + 1
    cap = n * width + 128 + 48 * len(columns)
    out = np.empty(cap, np.uint8)
    written = lib().fj_write_rows(cols, len(columns), n, ptr(out), cap)
    if written == 2**64 - 1:
        message = "row buffer too small"
        raise RuntimeError(message)
    return out[:written].tobytes()


def _category_text(name: str, columns: dict[str, list[str]]) -> str:
    """A small category (a few rows) in CIF text."""
    rows = len(next(iter(columns.values())))
    if rows == 1:
        return (
            "".join(f"_{name}.{k} {cif_token(str(v[0]))}\n" for k, v in columns.items())
            + "#\n"
        )
    head = "loop_\n" + "".join(f"_{name}.{k}\n" for k in columns)
    body = "".join(
        " ".join(cif_token(str(columns[k][r])) for k in columns) + "\n"
        for r in range(rows)
    )
    return head + body + "#\n"


def _cif_bytes_general(
    table: AtomTable,
    *,
    block: str = "structure",
    extra_columns: tuple[str, ...] = (),
    categories: dict[str, dict[str, list]] | None = None,
    entity_id: np.ndarray | None = None,
    model_num: int = 1,
) -> bytes:
    """The CIF text of ``table`` (``atom_site`` with the author numbering written twice).

    ``extra_columns`` names annotation columns (``table.extra``) to append as further
    ``atom_site`` items; ``categories`` adds small categories before ``atom_site``.
    """
    n = len(table)
    parts = [f"data_{block}\n#\n".encode()]
    for cat, cols in (categories or {}).items():
        parts.append(_category_text(cat, cols).encode())
    items = [
        "group_PDB",
        "id",
        "type_symbol",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_entity_id",
        "label_seq_id",
        "pdbx_PDB_ins_code",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "occupancy",
        "B_iso_or_equiv",
        "auth_seq_id",
        "auth_comp_id",
        "auth_asym_id",
        "auth_atom_id",
        "pdbx_PDB_model_num",
    ]
    hetero = np.where(table.hetero, "HETATM", "ATOM")
    if entity_id is None:
        # one entity per chain, numbered by first appearance (no bonds to say otherwise)
        chain_ids, _ = _factorize(table.chain_id)
        _, first, inverse = np.unique(chain_ids, return_index=True, return_inverse=True)
        entity = (np.argsort(np.argsort(first))[inverse.reshape(-1)] + 1).astype(
            np.int32
        )
    else:
        entity = np.asarray(entity_id, np.int32)
    xyz = np.ascontiguousarray(table.coord, np.float32)
    cols = [
        ("s", hetero, "?"),
        ("i", np.arange(1, n + 1, dtype=np.int32)),
        ("s", table.element, "?"),
        ("s", table.atom_name, "?"),
        ("c", "."),
        ("s", table.res_name, "?"),
        ("s", table.chain_id, "?"),
        ("i", entity),
        ("i", table.res_id.astype(np.int32)),
        ("s", table.ins_code, "?"),
        ("f", xyz[:, 0], 3),
        ("f", xyz[:, 1], 3),
        ("f", xyz[:, 2], 3),
        ("d", table.occupancy, 2),
        ("d", table.b_factor, 2),
        ("i", table.res_id.astype(np.int32)),
        ("s", table.res_name, "?"),
        ("s", table.chain_id, "?"),
        ("s", table.atom_name, "?"),
        ("c", str(model_num)),
    ]
    for name in extra_columns:
        values = np.asarray(table.get_annotation(name))
        items.append(name)
        if values.dtype.kind in "iu":
            cols.append(("i", values.astype(np.int32)))
        elif values.dtype.kind == "f":
            cols.append(("f", values.astype(np.float32), 3))
        elif values.dtype.kind == "b":
            cols.append(("i", values.astype(np.int32)))
        else:
            cols.append(("s", values, "?"))
    head = "loop_\n" + "".join(f"_atom_site.{i}\n" for i in items)
    parts.append(head.encode())
    parts.append(_rows(cols, n, {}))
    parts.append(b"#\n")
    return b"".join(parts)


_WCOL = np.dtype(
    [
        ("kind", "<i4"),
        ("dec", "<i4"),
        ("width", "<i4"),
        ("toklen", "<i4"),
        ("data", "<u8"),
        ("tok", "<u8"),
    ]
)
_ATOM_SITE_ITEMS = (
    "group_PDB",
    "id",
    "type_symbol",
    "label_atom_id",
    "label_alt_id",
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "pdbx_PDB_ins_code",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "B_iso_or_equiv",
    "auth_seq_id",
    "auth_comp_id",
    "auth_asym_id",
    "auth_atom_id",
    "pdbx_PDB_model_num",
)


def _ustr(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.dtype.kind != "U":
        values = values.astype(str)
    return np.ascontiguousarray(values)


def _format_handle(
    spec: list[tuple], n: int, threads: int | None
) -> tuple[int, list] | None:
    """Rows of the columns in ``spec`` as CIF text, formatted natively into a native handle (None: general path).

    Column specs: ``("s", U-array, null_token)``, ``("i", int32)``, ``("f", float32, decimals)``,
    ``("d", float64, decimals)``, ``("c", text)``, ``("id",)``, ``("entity", chain U-array)``,
    ``("het", bool)``.
    """
    d = lib()
    cols = np.zeros(len(spec), _WCOL)
    keep: list[object] = []
    for k, s in enumerate(spec):
        kind = s[0]
        row = cols[k]
        if kind in {"s", "entity"}:
            arr = _ustr(s[1])
            keep.append(arr)
            row["kind"], row["width"], row["data"] = (
                (0 if kind == "s" else 6),
                arr.dtype.itemsize // 4,
                arr.ctypes.data,
            )
            if kind == "s":
                tok = s[2].encode()
                keep.append(tok)
                row["toklen"], row["tok"] = (
                    len(tok),
                    C.cast(C.c_char_p(tok), C.c_void_p).value,
                )
        elif kind == "i":
            arr = np.ascontiguousarray(s[1], np.int32)
            keep.append(arr)
            row["kind"], row["data"] = 1, arr.ctypes.data
        elif kind in ("f", "d"):
            arr = np.ascontiguousarray(s[1], np.float32 if kind == "f" else np.float64)
            keep.append(arr)
            row["kind"], row["dec"], row["data"] = (
                (2 if kind == "f" else 4),
                s[2],
                arr.ctypes.data,
            )
        elif kind == "c":
            tok = s[1].encode()
            keep.append(tok)
            row["kind"], row["toklen"], row["tok"] = (
                3,
                len(tok),
                C.cast(C.c_char_p(tok), C.c_void_p).value,
            )
        elif kind == "id":
            row["kind"] = 5
        else:  # "het"
            arr = np.ascontiguousarray(s[1]).view(np.uint8)
            keep.append(arr)
            row["kind"], row["data"] = 7, arr.ctypes.data
    status = C.c_int(0)
    handle = d.fj_wr_format(
        cols.ctypes.data, len(cols), n, _threads(threads), C.byref(status)
    )
    if status.value or not handle:
        return None
    return handle, keep


def _handle_array(handle: int, threads: int | None) -> np.ndarray:
    d = lib()
    try:
        out = np.empty(d.fj_wr_size(handle), np.uint8)
        d.fj_wr_copy(handle, out.ctypes.data, _threads(threads))
    finally:
        d.fj_wr_free(handle)
    return out


def cif_parts(
    table: AtomTable,
    *,
    block: str = "structure",
    extra_columns: tuple[str, ...] = (),
    categories: dict[str, dict[str, list]] | None = None,
    entity_id: np.ndarray | None = None,
    model_num: int = 1,
    threads: int | None = None,
    save: str | None = None,
) -> list:
    """The CIF text of ``table`` as pieces to write in order (bytes and one numpy byte array of rows).

    With ``save=path`` the pieces are written to that file by the native threads instead (the list is empty).

    ``atom_site`` rows are formatted by one native call over the table's own buffers;
    :func:`cif_bytes` joins the pieces.  See :func:`cif_bytes` for the arguments.
    """
    n = len(table)
    items = list(_ATOM_SITE_ITEMS) + list(extra_columns)
    entity = ("entity", table.chain_id) if entity_id is None else ("i", entity_id)
    res_id = table.res_id
    xyz = table.coord
    if xyz.dtype != np.float32 or not xyz.flags.c_contiguous:
        xyz = np.ascontiguousarray(xyz, np.float32)
    spec: list[tuple] = [
        ("het", table.hetero),
        ("id",),
        ("s", table.element, "?"),
        ("s", table.atom_name, "?"),
        ("c", "."),
        ("s", table.res_name, "?"),
        ("s", table.chain_id, "?"),
        entity,
        ("i", res_id),
        ("s", table.ins_code, "?"),
        ("f", xyz[:, 0], 3),
        ("f", xyz[:, 1], 3),
        ("f", xyz[:, 2], 3),
        ("d", table.occupancy, 2),
        ("d", table.b_factor, 2),
        ("i", res_id),
        ("s", table.res_name, "?"),
        ("s", table.chain_id, "?"),
        ("s", table.atom_name, "?"),
        ("c", str(model_num)),
    ]
    for name in extra_columns:
        values = np.asarray(table.get_annotation(name))
        if values.dtype.kind in "iub":
            spec.append(("i", values.astype(np.int32)))
        elif values.dtype.kind == "f":
            spec.append(("f", values.astype(np.float32), 3))
        else:
            spec.append(("s", values, "?"))
    formatted = _format_handle(spec, n, threads)
    if formatted is None:
        general = _cif_bytes_general(
            table,
            block=block,
            extra_columns=extra_columns,
            categories=categories,
            entity_id=entity_id,
            model_num=model_num,
        )
        if save is None:
            return [general]
        Path(save).write_bytes(general)
        return []
    handle, keep = formatted
    head = [f"data_{block}\n#\n".encode()]
    for cat, cols in (categories or {}).items():
        head.append(_category_text(cat, cols).encode())
    head.append(("loop_\n" + "".join(f"_atom_site.{i}\n" for i in items)).encode())
    pre = b"".join(head)
    if save is not None:
        try:
            err = lib().fj_wr_save(
                handle, save.encode(), pre, len(pre), b"#\n", 2, _threads(threads)
            )
        finally:
            lib().fj_wr_free(handle)
        del keep
        if err:
            message = f"{save}: could not write (errno {err})"
            raise OSError(message)
        return []
    rows = _handle_array(handle, threads)
    del keep
    return [pre, rows, b"#\n"]


def cif_bytes(table: AtomTable, **kwargs: object) -> bytes:
    """The CIF text of ``table`` (``atom_site`` with the author numbering written twice).

    ``extra_columns`` names annotation columns (``table.extra``) to append as further
    ``atom_site`` items; ``categories`` adds small categories before ``atom_site``.
    """
    return b"".join(
        p if isinstance(p, bytes) else memoryview(p) for p in cif_parts(table, **kwargs)
    )  # type: ignore[arg-type]


def write_cif(path: str | Path, table: AtomTable, **kwargs: object) -> Path:
    """Write ``table`` as an mmCIF file (``.gz`` gzip-compresses).  See :func:`cif_bytes`."""
    path = Path(path)
    kwargs.setdefault("block", path.name.split(".")[0] or "structure")
    if path.suffix != ".gz":
        cif_parts(table, save=str(path), **kwargs)  # type: ignore[arg-type]
        return path
    parts = cif_parts(table, **kwargs)  # type: ignore[arg-type]
    opener = (
        (lambda: gzip.open(path, "wb", compresslevel=3))  # noqa: SIM115
        if path.suffix == ".gz"
        else (lambda: open(path, "wb"))  # noqa: SIM115
    )
    with opener() as handle:
        for p in parts:
            handle.write(p if isinstance(p, bytes) else memoryview(p))
    return path


def pdb_buffer(table: AtomTable, *, threads: int | None = None) -> np.ndarray:
    """PDB text of ``table`` as a uint8 array (one-character chain ids; serial and residue numbers wrap)."""
    n = len(table)
    name, resn, chain, ins, elem = (
        _ustr(table.atom_name),
        _ustr(table.res_name),
        _ustr(table.chain_id),
        _ustr(table.ins_code),
        _ustr(table.element),
    )
    xyz = np.ascontiguousarray(table.coord, np.float32)
    occ = np.ascontiguousarray(table.occupancy, np.float64)
    bfac = np.ascontiguousarray(table.b_factor, np.float64)
    resid = np.ascontiguousarray(table.res_id, np.int32)
    hetero = np.ascontiguousarray(table.hetero).view(np.uint8)
    out = np.empty(n * 81 + 4, np.uint8)
    w = lambda a: a.dtype.itemsize // 4
    status = lib().fj_fast_write_pdb(
        n,
        ptr(xyz),
        ptr(occ),
        ptr(bfac),
        ptr(resid),
        ptr(name),
        w(name),
        ptr(resn),
        w(resn),
        ptr(chain),
        w(chain),
        ptr(ins),
        w(ins),
        ptr(elem),
        w(elem),
        ptr(hetero),
        ptr(out),
        _threads(threads),
    )
    if status == 2:
        message = "Some chain IDs exceed 1 character"
        raise ValueError(message)
    if status:
        return np.frombuffer(_pdb_bytes_general(table), np.uint8)
    out[n * 81 :] = np.frombuffer(b"END\n", np.uint8)
    return out


def pdb_bytes(table: AtomTable) -> bytes:
    """PDB text of ``table`` (see :func:`pdb_buffer`)."""
    return pdb_buffer(table).tobytes()


def write_pdb(
    path: str | Path, table: AtomTable, *, threads: int | None = None
) -> Path:
    """Write ``table`` as a PDB file."""
    path = Path(path)
    out = pdb_buffer(table, threads=threads)
    err = lib().fj_file_write(
        str(path).encode(),
        (C.c_void_p * 1)(ptr(out)),
        (C.c_size_t * 1)(len(out)),
        1,
        _threads(threads),
    )
    if err:
        message = f"{path}: could not write (errno {err})"
        raise OSError(message)
    return path


def _pdb_bytes_general(table: AtomTable) -> bytes:
    """PDB text of ``table`` (one-character chain ids; serial and residue numbers wrap)."""
    n = len(table)
    if n and max(len(c) for c in set(table.chain_id.tolist())) > 1:
        message = "Some chain IDs exceed 1 character"
        raise ValueError(message)
    name_ids, name_tab = _factorize(table.atom_name)
    resn_ids, resn_tab = _factorize(table.res_name)
    chain_ids, chain_tab = _factorize(table.chain_id)
    ins_ids, ins_tab = _factorize(table.ins_code)
    elem_ids, elem_tab = _factorize(np.char.upper(table.element.astype(str)))
    texts = []
    base = []
    for tab in (name_tab, resn_tab, chain_tab, ins_tab, elem_tab):
        base.append(len(texts))
        texts.extend(tab)
    tab = _Table(texts)
    ids = [
        np.ascontiguousarray(a + b, np.int32)
        for a, b in zip(
            (name_ids, resn_ids, chain_ids, ins_ids, elem_ids), base, strict=True
        )
    ]
    xyz = np.ascontiguousarray(table.coord, np.float32)
    occ = np.ascontiguousarray(table.occupancy, np.float64)
    bfac = np.ascontiguousarray(table.b_factor, np.float64)
    resid = np.ascontiguousarray(table.res_id, np.int32)
    hetero = np.ascontiguousarray(table.hetero, np.uint8)
    cap = n * 82 + 16
    out = np.empty(cap, np.uint8)
    written = lib().fj_write_pdb(
        n,
        ptr(xyz),
        ptr(occ),
        ptr(bfac),
        ptr(resid),
        *(ptr(a) for a in ids),
        ptr(hetero),
        ptr(tab.offsets),
        ptr(tab.blob),
        1,
        ptr(out),
        cap,
    )
    return out[:written].tobytes() + b"END\n"
