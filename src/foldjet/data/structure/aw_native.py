"""Python side of ``_native/fjstruct_parse.cpp``: the per-residue loops of the parse."""

from __future__ import annotations

import ctypes as C

import numpy as np

from foldjet.data.structure._lib import lib, ptr

_I64 = np.int64
_READY = False


def _proto() -> C.CDLL:
    global _READY  # noqa: PLW0603
    d = lib()
    if not _READY:
        d.fj_polymer_pairs.restype = C.c_int64
        d.fj_polymer_pairs.argtypes = (
            [C.c_int64] + [C.c_void_p] * 9 + [C.c_int64, C.c_void_p]
        )
        _READY = True
    return d


def polymer_pairs(
    chain: np.ndarray,
    tid: np.ndarray,
    res_id: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    csr: tuple[np.ndarray, np.ndarray, np.ndarray],
    res_of: np.ndarray,
    coord: int,
) -> np.ndarray:
    """``[K, 2]`` (leaving-side atom, entering-side atom) of each new link between consecutive residues."""
    d = _proto()
    n = len(chain)
    arrs = [
        np.ascontiguousarray(a, _I64)
        for a in (chain, tid, res_id, p0, p1, csr[0], csr[1], csr[2], res_of)
    ]
    out = np.empty((max(n, 1), 2), _I64)
    k = d.fj_polymer_pairs(n, *[ptr(a) for a in arrs], coord, ptr(out))
    return out[:k].copy()


_LINK_READY = False


def link_chemistry(
    arrays: list, scalars: list
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run ``fj_link_chemistry``; returns ``(status, alive, rows, charge, err)``."""
    global _LINK_READY  # noqa: PLW0603
    d = lib()
    if not _LINK_READY:
        d.fj_link_chemistry.restype = C.c_int64
        # n, m, rows, elem, res, ident, name, charge, finite, hasnan, preserve | ne, e_hyd, e_kind, e_defval, e_upo, vtab,
        # cmin, cspan, vw, nl, lpc | pair_of, pair_grp_off, grp_name_off, grp_names, lost, expected, site0, site1 | outputs
        i64, vp = C.c_int64, C.c_void_p
        d.fj_link_chemistry.argtypes = (
            [i64, i64]
            + [vp] * 9
            + [i64]
            + [vp] * 5
            + [i64] * 4
            + [vp]
            + [vp] * 8
            + [vp] * 4
        )
        _LINK_READY = True
    (
        rows,
        elem,
        res,
        ident,
        name,
        charge,
        finite,
        hasnan,
        preserve,
        e_hyd,
        e_kind,
        e_defval,
        e_upo,
        vtab,
        lpc,
        pair_of,
        pair_grp_off,
        grp_name_off,
        grp_names,
        lost,
        expected,
        site0,
        site1,
    ) = arrays
    n, ne, cmin, cspan, vw, nl = scalars
    m = len(rows)
    alive = np.empty(n, np.uint8)
    rows_out = np.empty((max(m, 1), 3), _I64)
    nrows = np.zeros(1, _I64)
    err = np.zeros(4, _I64)
    status = d.fj_link_chemistry(
        n,
        m,
        ptr(rows),
        ptr(elem),
        ptr(res),
        ptr(ident),
        ptr(name),
        ptr(charge),
        ptr(finite),
        ptr(hasnan),
        ptr(preserve),
        ne,
        ptr(e_hyd),
        ptr(e_kind),
        ptr(e_defval),
        ptr(e_upo),
        ptr(vtab),
        cmin,
        cspan,
        vw,
        nl,
        ptr(lpc),
        ptr(pair_of),
        ptr(pair_grp_off),
        ptr(grp_name_off),
        ptr(grp_names),
        ptr(lost),
        ptr(expected),
        ptr(site0),
        ptr(site1),
        ptr(alive),
        ptr(rows_out),
        ptr(nrows),
        ptr(err),
    )
    return (
        int(status),
        alive.astype(bool),
        rows_out[: int(nrows[0])].copy(),
        charge,
        err,
    )


_WL_READY = False


def wl_hash(colors: list[str], pairs: np.ndarray) -> str:
    """Hex digest of the 3-round Weisfeiler-Lehman refinement of a coloured graph (ASCII colours)."""
    global _WL_READY  # noqa: PLW0603
    d = lib()
    if not _WL_READY:
        d.fj_wl_hash.restype = C.c_int64
        d.fj_wl_hash.argtypes = [
            C.c_int64,
            C.c_char_p,
            C.c_void_p,
            C.c_int64,
            C.c_void_p,
            C.c_char_p,
        ]
        _WL_READY = True
    off = np.zeros(len(colors) + 1, _I64)
    np.cumsum([len(c) for c in colors], out=off[1:])
    pairs = np.ascontiguousarray(pairs, _I64)
    out = C.create_string_buffer(33)
    d.fj_wl_hash(
        len(colors),
        "".join(colors).encode("ascii"),
        ptr(off),
        len(pairs),
        ptr(pairs),
        out,
    )
    return out.raw[:32].decode("ascii")


_TA_READY = False


def template_annotations(
    n: int,
    rcode: np.ndarray,
    name: np.ndarray,
    nc: int,
    off: np.ndarray,
    tid: np.ndarray,
    ntv: int,
    tv: np.ndarray,
    has: np.ndarray,
    cols: np.ndarray,
    stereo_miss: np.ndarray,
) -> None:
    """Fill the unset entries of ``cols`` ([7, n] int32, in place) from the component templates."""
    global _TA_READY  # noqa: PLW0603
    d = lib()
    if not _TA_READY:
        d.fj_template_annotations.restype = C.c_int64
        d.fj_template_annotations.argtypes = (
            [C.c_int64]
            + [C.c_void_p] * 2
            + [C.c_int64]
            + [C.c_void_p] * 2
            + [C.c_int64]
            + [C.c_void_p] * 4
        )
        _TA_READY = True
    arrs = [
        np.ascontiguousarray(a) for a in (rcode, name, off, tid, tv, has, stereo_miss)
    ]
    assert cols.flags.c_contiguous and cols.dtype == np.int32
    d.fj_template_annotations(
        n,
        ptr(arrs[0]),
        ptr(arrs[1]),
        nc,
        ptr(arrs[2]),
        ptr(arrs[3]),
        ntv,
        ptr(arrs[4]),
        ptr(arrs[5]),
        ptr(cols),
        ptr(arrs[6]),
    )
