"""Load the prebuilt native structure library (C ABI, ``ctypes``).

The library is built per architecture by ``_native/build.sh`` and shipped in the wheel; there
is no compile at first use.  A missing or unloadable library is an error, never a silent
fallback to a slow Python path.
"""

from __future__ import annotations

import ctypes as C
from functools import lru_cache
from pathlib import Path

import numpy as np

__all__ = ["NativeLibraryMissingError", "lib", "ptr"]

_DIR = Path(__file__).parent / "_native"

SPAN = np.dtype([("off", "<u4"), ("len", "<u4")])


class NativeLibraryMissingError(ImportError):
    """The prebuilt ``libfjstruct_*.so`` for this machine is not there."""


def _flags() -> set[str]:
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return set()
    for line in text.splitlines():
        if line.startswith("flags"):
            return set(line.split(":", 1)[1].split())
    return set()


def _candidates() -> list[Path]:
    flags = _flags()
    names = []
    if {"avx2", "bmi2", "fma", "movbe"} <= flags:
        names.append("libfjstruct_x86-64-v3.so")
    names.append("libfjstruct_x86-64.so")
    return [_DIR / n for n in names]


def ptr(array: np.ndarray) -> int:
    """Address of a numpy array's data."""
    return array.__array_interface__["data"][0]


@lru_cache(maxsize=1)
def lib() -> C.CDLL:
    """The loaded library with its prototypes set."""
    errors = []
    for path in _candidates():
        if not path.exists():
            errors.append(f"{path.name}: not built")
            continue
        try:
            dll = C.CDLL(str(path))
        except OSError as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        _prototypes(dll)
        return dll
    message = "no usable native structure library in " + str(_DIR) + ": " + "; ".join(errors)
    raise NativeLibraryMissingError(message)


def _prototypes(d: C.CDLL) -> None:
    vp, sz, ci, cp = C.c_void_p, C.c_size_t, C.c_int, C.c_char_p
    sig = {
        "fj_cif_read": (vp, [vp, sz, cp, ci, ci]),
        "fj_free": (None, [vp]),
        "fj_res_blocks_seen": (ci, [vp]),
        "fj_res_block_name": (cp, [vp]),
        "fj_res_ncats": (ci, [vp]),
        "fj_res_cat_name": (cp, [vp, ci]),
        "fj_res_cat_find": (ci, [vp, cp]),
        "fj_res_nitems": (ci, [vp, ci]),
        "fj_res_item_name": (cp, [vp, ci, ci]),
        "fj_res_nrows": (sz, [vp, ci]),
        "fj_res_is_loop": (ci, [vp, ci]),
        "fj_res_col": (vp, [vp, ci, ci, C.POINTER(sz)]),
        "fj_span_f64": (sz, [vp, vp, sz, vp, C.c_double, C.c_double]),
        "fj_span_f32": (sz, [vp, vp, sz, vp, C.c_float, C.c_float]),
        "fj_span_i32": (sz, [vp, vp, sz, vp, C.c_int32, C.c_int32]),
        "fj_span_intern": (vp, [vp, vp, sz, vp]),
        "fj_intern_count": (sz, [vp]),
        "fj_intern_str": (vp, [vp, sz, C.POINTER(sz)]),
        "fj_intern_free": (None, [vp]),
        "fj_col_strings": (vp, [vp, vp, ci, ci, vp, sz, C.POINTER(sz), C.POINTER(sz)]),
        "fj_span_nulls": (None, [vp, sz, vp]),
        "fj_block_index": (sz, [vp, sz, ci, vp, vp, sz]),
        "fj_pdb_read": (vp, [vp, sz, ci]),
        "fj_pdb_rows": (sz, [vp]),
        "fj_pdb_col": (vp, [vp, ci]),
        "fj_fast_read": (vp, [cp, vp, sz, ci, ci, ci, ci, ci, C.POINTER(ci)]),
        "fj_fast_info": (None, [vp, vp]),
        "fj_fast_fill": (ci, [vp, vp, ci]),
        "fj_fast_free": (None, [vp]),
        "fj_wr_format": (vp, [vp, ci, sz, ci, C.POINTER(ci)]),
        "fj_wr_size": (sz, [vp]),
        "fj_wr_copy": (None, [vp, vp, ci]),
        "fj_wr_free": (None, [vp]),
        "fj_fast_write_pdb": (ci, [sz, vp, vp, vp, vp, vp, ci, vp, ci, vp, ci, vp, ci, vp, ci, vp, vp, ci]),
        "fj_cl_prepare": (vp, [vp, vp, ci, sz, ci, C.POINTER(ci)]),
        "fj_cl_size": (sz, [vp]),
        "fj_cl_fill": (None, [vp, vp, ci]),
        "fj_cl_free": (None, [vp]),
        "fj_serialize_looped_mt": (sz, [vp, vp, ci, sz, ci, vp, sz]),
        "fj_wr_save": (ci, [vp, cp, cp, sz, cp, sz, ci]),
        "fj_file_write": (ci, [cp, vp, vp, ci, ci]),
        "fj_first_altloc": (None, [sz, vp, vp, vp, vp, vp, vp, vp, vp]),
        "fj_residue_starts": (sz, [sz, vp, vp, vp, vp, vp]),
        "fj_write_rows": (sz, [vp, ci, sz, vp, sz]),
        "fj_write_pdb": (sz, [sz, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, C.c_int32, vp, sz]),
        "fj_factorize_u64": (sz, [vp, sz, vp, vp]),
        "fj_serialize_looped": (sz, [vp, vp, ci, sz, vp, sz]),
        "fj_cif_loop_rows": (sz, [vp, vp, ci, sz, vp, sz]),
        "fj_cifdict_parse": (vp, [cp, sz, C.POINTER(ci)]),
        "fj_cifdict_free": (None, [vp]),
        "fj_cifdict_keys": (vp, [vp, C.POINTER(sz), C.POINTER(sz)]),
        "fj_cifdict_counts": (vp, [vp]),
        "fj_dp_parse": (vp, [vp, sz, ci, C.POINTER(ci)]),
        "fj_dp_free": (None, [vp]),
        "fj_dp_keys": (vp, [vp, C.POINTER(sz), C.POINTER(sz)]),
        "fj_dp_counts": (vp, [vp]),
        "fj_dp_column_size": (sz, [vp, sz]),
        "fj_dp_column_fill": (None, [vp, sz, vp]),
        "fj_cifdict_nbytes": (vp, [vp]),
        "fj_cifdict_values": (vp, [vp, C.POINTER(sz)]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(d, name)
        fn.restype = res
        fn.argtypes = args
