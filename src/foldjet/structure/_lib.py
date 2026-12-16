"""Load the prebuilt native structure libraries (C ABI, ``ctypes``).

The libraries are built per CPU level by ``_native/build.sh`` and shipped in the wheel together with
``_native/MANIFEST.json`` (names, level, sha256); there is no compile at first use.  At load time the
best level this CPU supports is chosen once (``x86-64-v4`` AVX-512, ``x86-64-v3`` AVX2/BMI2/FMA,
``x86-64`` baseline), unless ``FOLDJET_NATIVE_LEVEL`` names one.  A missing, corrupt or unloadable
library is an error that lists every path tried and the build command, never a silent fallback to a
slow Python path.
"""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import platform
from functools import lru_cache
from pathlib import Path

import numpy as np

from foldjet import env as _env

__all__ = ["LEVELS", "NativeLibraryMissingError", "lib", "load_native", "native_level", "ptr"]

_DIR = Path(__file__).parent / "_native"

SPAN = np.dtype([("off", "<u4"), ("len", "<u4")])

# best first; each entry: level -> /proc/cpuinfo flags that must all be present
LEVELS: dict[str, frozenset[str]] = {
    "x86-64-v4": frozenset({"avx2", "bmi1", "bmi2", "fma", "movbe", "f16c", "abm", "avx512f", "avx512bw",
                            "avx512cd", "avx512dq", "avx512vl"}),
    "x86-64-v3": frozenset({"avx2", "bmi1", "bmi2", "fma", "movbe", "f16c", "abm"}),
    "x86-64": frozenset(),
}
_BUILD_HINT = "build them in a CPU job with:  bash src/foldjet/structure/_native/build.sh  (see docs: native libraries)"


class NativeLibraryMissingError(ImportError):
    """The prebuilt ``libfjstruct_*.so`` / ``libfjgeom_*.so`` for this machine is not there."""


def _flags() -> set[str]:
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return set()
    for line in text.splitlines():
        if line.startswith("flags"):
            return set(line.split(":", 1)[1].split())
    return set()


def _levels_for_cpu() -> list[str]:
    """Levels this CPU can run, best first."""
    flags = _flags()
    return [name for name, need in LEVELS.items() if need <= flags]


@lru_cache(maxsize=1)
def _manifest() -> dict[tuple[str, str], dict]:
    """``(library, level) -> manifest entry``; empty when there is no manifest."""
    try:
        data = json.loads((_DIR / "MANIFEST.json").read_text())
    except (OSError, ValueError):
        return {}
    return {(e["library"], e["level"]): e for e in data.get("libraries", [])}


def _order() -> tuple[list[str], bool]:
    """(levels to try, strict).  Strict = FOLDJET_NATIVE_LEVEL was given: only that level, no fallback."""
    forced = (_env.get_str("FOLDJET_NATIVE_LEVEL") or "").strip()
    if forced:
        if forced not in LEVELS:
            raise NativeLibraryMissingError(f"FOLDJET_NATIVE_LEVEL={forced!r} is not one of {sorted(LEVELS)}")
        return [forced], True
    return _levels_for_cpu(), False


def native_level() -> str:
    """The level the structure library loads (``"x86-64-v4"``, ``"x86-64-v3"`` or ``"x86-64"``)."""
    lib()
    return _loaded["fjstruct"]


_loaded: dict[str, str] = {}


def load_native(stem: str) -> C.CDLL:
    """Load ``lib<stem>_<level>.so`` for the best usable level (raw ``CDLL``, prototypes not set)."""
    if platform.machine() not in {"x86_64", "AMD64"}:
        raise NativeLibraryMissingError(
            f"the prebuilt native libraries are x86-64 only; this machine is {platform.machine()}. {_BUILD_HINT}"
        )
    levels, strict = _order()
    manifest = _manifest()
    errors, tried = [], []
    for level in levels:
        path = _DIR / f"lib{stem}_{level}.so"
        tried.append(str(path))
        if not path.exists():
            errors.append(f"{path.name}: not built")
            continue
        entry = manifest.get((stem, level))
        if entry is not None and hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            errors.append(f"{path.name}: sha256 differs from MANIFEST.json (corrupt or rebuilt without the manifest)")
            continue
        try:
            dll = C.CDLL(str(path))
        except OSError as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        _loaded[stem] = level
        return dll
    cpu = ",".join(_levels_for_cpu()) or "none"
    raise NativeLibraryMissingError(
        f"no usable native library lib{stem}_*.so (CPU levels supported: {cpu}"
        + (f"; FOLDJET_NATIVE_LEVEL={levels[0]}" if strict else "")
        + "). Tried: " + "; ".join(tried) + ". Errors: " + "; ".join(errors or ["none"]) + ". " + _BUILD_HINT
    )


def ptr(array: np.ndarray) -> int:
    """Address of a numpy array's data."""
    return array.__array_interface__["data"][0]


@lru_cache(maxsize=1)
def lib() -> C.CDLL:
    """The loaded library with its prototypes set."""
    dll = load_native("fjstruct")
    _prototypes(dll)
    return dll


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
        "fj_dp_parse": (vp, [vp, sz, ci, C.POINTER(ci)]),
        "fj_dp_free": (None, [vp]),
        "fj_dp_keys": (vp, [vp, C.POINTER(sz), C.POINTER(sz)]),
        "fj_dp_counts": (vp, [vp]),
        "fj_dp_column_size": (sz, [vp, sz]),
        "fj_dp_column_fill": (None, [vp, sz, vp]),
        "fj_cifdict_nbytes": (vp, [vp]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(d, name)
        fn.restype = res
        fn.argtypes = args
