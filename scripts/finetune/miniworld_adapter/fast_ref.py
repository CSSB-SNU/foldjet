"""Bit-identical, cached reference conformers for FoldJet's featuriser (``foldjet.data.featurise.ref``).

What the featuriser does per residue / ligand instance of an example, twice per example (once with the per-sample RandomState, once with
the fixed frames seed 12312837): build the CCD component's RDKit mol, draw ``seed = random_state.randint(1, 1 << 31)``, embed an ETKDGv3
conformer with that seed, then ``random_augmentation`` (draws more numbers from ``random_state``) and build the per-atom features.

Everything except the ``random_state`` stream is a pure function of the CCD code:
  * the RDKit mol is cached per CCD code (per process): ``ref.mol_from_ccd`` is wrapped;
  * the embedded conformer is a pure function of (CCD code, seed): ``ref.random_conformer`` is wrapped. In the deterministic frames pass
    the seed sequence is fixed (the augmentation draws a fixed number of normals whatever the coordinates), so (CCD code, seed) repeats
    from example to example: those conformers are read from a prebuilt on-disk cache (``FT_CONF_CACHE``) and misses are computed and
    kept in memory (bounded). The per-sample pass uses fresh random seeds (never repeated): it is computed (RDKit) every time and never
    stored.
``random_state`` is advanced exactly as without the cache (the wrapped functions draw nothing), so every downstream draw is unchanged.
A component built from SMILES (no CCD code on its atoms) is never cached.
"""

from __future__ import annotations

import contextlib
import glob
import os
import pickle
from typing import Any

import numpy as np

_MOLS: dict[str, Any] = {}
_CONF: dict[tuple, Any] = {}
_CONF_MAX = int(os.environ.get("FT_CONF_MEM_MAX", "300000"))
_state = {
    "cacheable": False,
    "installed": False,
    "hits": 0,
    "misses": 0,
    "stored": 0,
    "calls": 0,
    "preloaded": 0,
}
_MISSING = object()
_ORIG: dict[str, Any] = {}


def stats() -> dict[str, int]:
    return dict(_state, conf_entries=len(_CONF), mol_entries=len(_MOLS))


@contextlib.contextmanager
def cacheable(flag: bool = True):
    """Conformers drawn inside this context (the deterministic frames pass) are read from / kept in the conformer cache."""
    prev = _state["cacheable"]
    _state["cacheable"] = flag
    try:
        yield
    finally:
        _state["cacheable"] = prev


def load_cache(path: str | None) -> int:
    """Load every ``*.pkl`` shard (dict {(ccd, seed, max_iter): float32 [n_atoms, 3] | None}) of ``path`` (a directory or one file)."""
    if not path:
        return 0
    files = (
        sorted(glob.glob(os.path.join(path, "**", "*.pkl"), recursive=True))
        if os.path.isdir(path)
        else [path]
    )
    n = 0
    for f in files:
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        _CONF.update(d)
        n += len(d)
    _state["preloaded"] += n
    return n


class _Point:
    __slots__ = ("x", "y", "z")

    def __init__(self, xyz) -> None:
        self.x, self.y, self.z = (float(v) for v in xyz)


class _Conformer:
    """A cached conformer: what ``ref.reference`` reads of an RDKit one."""

    def __init__(self, positions: np.ndarray) -> None:
        self.positions = positions

    def GetAtomPosition(self, i: int) -> _Point:  # noqa: N802 - RDKit's name
        return _Point(self.positions[i])


def _code(mol) -> str | None:
    """The CCD code a component mol was built for (None for a SMILES mol)."""
    if mol.GetNumAtoms() == 0:
        return None
    info = mol.GetAtomWithIdx(0).GetPDBResidueInfo()
    return None if info is None else info.GetResidueName().strip()


def mol(code: str, ccd) -> Any:
    """The (cached) RDKit mol of a CCD component, None if it has no CCD entry or RDKit cannot build it."""
    from foldjet.data.featurise import ref

    got = _MOLS.get(code, _MISSING)
    if got is not _MISSING:
        return got
    entry = ccd.get(code)
    built = None
    if entry:
        try:
            built = _ORIG.get("mol_from_ccd", ref.mol_from_ccd)(entry)
        except ref.MolError:
            built = None
    _MOLS[code] = built
    return built


def embed(mol, res_name, seed, max_iterations):  # noqa: ARG001 - res_name kept for the call signature
    """The conformer before augmentation: float32 [n_atoms, 3] in the mol atom order, or None if RDKit fails."""
    from foldjet.data.featurise import ref

    conformer = _ORIG.get("random_conformer", ref.random_conformer)(
        mol, seed, max_iterations
    )
    if not conformer:
        return None
    return np.array(
        [
            [c.x, c.y, c.z]
            for c in (conformer.GetAtomPosition(i) for i in range(mol.GetNumAtoms()))
        ],
        dtype=np.float32,
    )


def frames_seeds(n: int) -> list[int]:
    """The first ``n`` RDKit seeds of the deterministic frames pass (RandomState(12312837); every instance draws one seed then the augmentation draws)."""
    from foldjet.data.featurise import ref

    r = np.random.RandomState(12312837)
    out = []
    for _ in range(n):
        out.append(int(r.randint(1, 1 << 31)))
        ref.random_augmentation(np.zeros((3, 3)), r)
    return out


def install() -> None:
    """Wrap ``ref.mol_from_ccd`` and ``ref.random_conformer`` (idempotent)."""
    if _state["installed"]:
        return
    from foldjet.data.featurise import ref

    _ORIG["mol_from_ccd"] = ref.mol_from_ccd
    _ORIG["random_conformer"] = ref.random_conformer

    def mol_from_ccd(entry):
        code = entry["_chem_comp.id"][0]
        got = _MOLS.get(code, _MISSING)
        if got is _MISSING:
            try:
                got = _ORIG["mol_from_ccd"](entry)
            except ref.MolError:
                got = None
            _MOLS[code] = got
        if got is None:
            raise ref.MolError(code)
        return got

    def random_conformer(mol_, seed, max_iterations):
        _state["calls"] += 1
        code = _code(mol_)
        if code is None:
            return _ORIG["random_conformer"](mol_, seed, max_iterations)
        key = (code, int(seed), max_iterations)
        if _state["cacheable"]:
            got = _CONF.get(key, _MISSING)
            if got is not _MISSING:
                _state["hits"] += 1
                return None if got is None else _Conformer(got)
            _state["misses"] += 1
        if _REC is not None:
            # recording pass: collect the embeds and fall back to the CCD positions; the result of this pass is discarded
            _REC.append((code, int(seed), max_iterations, mol_))
            return None
        if key in _PRE:
            positions = _PRE[key]
        else:
            positions = embed(mol_, code, seed, max_iterations)
        if _state["cacheable"] and len(_CONF) < _CONF_MAX:
            _CONF[key] = positions
            _state["stored"] += 1
        return None if positions is None else _Conformer(positions)

    ref.mol_from_ccd = mol_from_ccd
    ref.random_conformer = random_conformer
    _state["installed"] = True


# ---------------------------------------------------------------------------------------------------------------- parallel embedding of slow examples
# The embedding is a pure function of (mol, seed, max_iterations). A rare example (e.g. a photosystem with ~50 chlorophyll instances: RDKit ETKDG FAILS on CLA after
# 9-18 s each, 100+ s per example) is dominated by a few slow embeds. ``record`` runs the per-sample reference pass once with placeholder conformers and collects
# the (code, seed) of every embed (the random_state draws do not depend on the coordinates); ``precompute`` embeds them (sequentially for the first
# FT_EMBED_SERIAL_S seconds, the rest on FT_EMBED_THREADS threads: RDKit releases the GIL) into ``_PRE``; the real pass then reads ``_PRE``. Same values, same order of draws.
_REC: list | None = None
_PRE: dict = {}


def record_start() -> None:
    global _REC  # noqa: PLW0603 - module-level recording buffer
    _REC = []


def record_stop() -> list:
    global _REC
    rec, _REC = _REC or [], None
    return rec


def precompute(rec: list) -> None:
    import time
    from concurrent.futures import ThreadPoolExecutor

    serial_s = float(os.environ.get("FT_EMBED_SERIAL_S", "0"))
    threads = int(os.environ.get("FT_EMBED_THREADS", "8"))
    t0 = time.perf_counter()
    todo = []
    for code, seed, mi, mol_ in rec:
        if time.perf_counter() - t0 < serial_s:
            _PRE[(code, seed, mi)] = embed(mol_, code, seed, mi)
        else:
            todo.append((code, seed, mi, mol_))
    if todo:
        _state["parallel_embeds"] = _state.get("parallel_embeds", 0) + len(todo)
        with ThreadPoolExecutor(threads) as ex:
            for (code, seed, mi, _), res in zip(
                todo,
                ex.map(lambda a: embed(a[3], a[0], a[1], a[2]), todo),
                strict=False,
            ):
                _PRE[(code, seed, mi)] = res


def has_big_component(res_names, ccd, min_heavy: int | None = None) -> bool:
    """True when one of the CCD codes of the example is large (>= FT_EMBED_PAR_MIN_HEAVY heavy atoms, default 40): only those can make an embed take seconds
    (CLA, 65 heavy atoms: every RDKit ETKDG attempt fails after 9-18 s); the recording passes are skipped for ordinary examples.
    """
    limit = (
        int(os.environ.get("FT_EMBED_PAR_MIN_HEAVY", "40"))
        if min_heavy is None
        else min_heavy
    )
    for code in {str(c) for c in res_names}:
        m = mol(code, ccd)
        if m is not None and m.GetNumHeavyAtoms() >= limit:
            return True
    return False
