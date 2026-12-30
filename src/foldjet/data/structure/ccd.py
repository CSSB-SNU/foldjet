"""The Chemical Component Dictionary (``components.cif``, 428 MB, ~44 000 blocks) by block.

A one-pass native scan records where every ``data_<code>`` block starts (kept on disk, keyed
by file name, size and mtime); a lookup then parses just that block with the native reader.
Nothing here parses the whole file.

``component`` returns what ``biotite``'s ``pdbx.get_component`` (ideal coordinates) gives and
what Protenix's ``get_component_atom_array`` adds to it: ``leaving_atom_flag``,
``alt_atom_id``, ``pdbx_component_atom_id`` and ``central_to_leaving_groups``.
"""

from __future__ import annotations

import mmap
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from foldjet.data.structure._lib import lib, ptr
from foldjet.data.structure.io import CifBlock, read_cif_block
from foldjet.data.structure.table import AtomTable

__all__ = ["CcdIndex", "Component"]

# (value_order, aromatic) -> bond type, the numbering of biotite's BondType
_ORDER = {
    ("SING", "N"): 1,
    ("DOUB", "N"): 2,
    ("TRIP", "N"): 3,
    ("QUAD", "N"): 4,
    ("SING", "Y"): 5,
    ("DOUB", "Y"): 6,
    ("TRIP", "Y"): 7,
}


class Component(AtomTable):
    """An :class:`AtomTable` of one component, plus its leaving-group map."""

    central_to_leaving_groups: dict[str, list[list[str]]] | None = None


def _cache_path(source: str) -> Path:
    from foldjet.runtime import paths

    info = os.stat(source)
    return (
        paths.home()
        / "ccd"
        / f"block_index.{Path(source).name}.{info.st_size}.{info.st_mtime_ns}.npz"
    )


class CcdIndex:
    """Block offsets of a CCD-style multi-block CIF, and per-code parsing."""

    def __init__(self, path: str | Path, *, threads: int = 4) -> None:
        self.path = str(path)
        with open(self.path, "rb") as handle:
            self._map = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        self._array = np.frombuffer(self._map, np.uint8)
        starts, names = self._load(threads)
        self._ends = np.append(starts[1:], len(self._array))
        self._starts = starts
        self._where = {n: i for i, n in enumerate(names)}
        self._blocks: dict[str, CifBlock] = {}

    def _scan(self, threads: int) -> tuple[np.ndarray, list[str]]:
        base = self._array.ctypes.data
        n = len(self._array)
        count = lib().fj_block_index(base, n, threads, None, None, 0)
        starts = np.empty(count, np.uint64)
        lengths = np.empty(count, np.uint32)
        lib().fj_block_index(base, n, threads, ptr(starts), ptr(lengths), count)
        names = [
            bytes(self._array[s + 5 : s + 5 + ln]).decode()
            for s, ln in zip(starts.tolist(), lengths.tolist(), strict=True)
        ]
        return starts.astype(np.int64), names

    def _load(self, threads: int) -> tuple[np.ndarray, list[str]]:
        cache = None
        try:
            cache = _cache_path(self.path)
        except OSError:
            cache = None
        if cache is not None and cache.exists():
            with np.load(cache) as table:
                return table["starts"], [str(x) for x in table["names"]]
        starts, names = self._scan(threads)
        if cache is not None:
            part = cache.with_name(f"{cache.name}.{os.getpid()}.part.npz")
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(part, starts=starts, names=np.array(names))
                part.replace(cache)
            except OSError:
                part.unlink(missing_ok=True)
        return starts, names

    # --- mapping-like access to the codes
    def __contains__(self, code: object) -> bool:
        return code in self._where

    def __len__(self) -> int:
        return len(self._where)

    def keys(self) -> list[str]:
        """Every code, in file order."""
        return list(self._where)

    def block(self, code: str) -> CifBlock:
        """The parsed block of ``code`` (kept)."""
        if code not in self._blocks:
            i = self._where[code]
            raw = bytes(self._array[self._starts[i] : self._ends[i]])
            self._blocks[code] = read_cif_block(raw)
        return self._blocks[code]

    def chem_comp(self, code: str, item: str) -> str:
        """``_chem_comp.<item>`` of ``code`` (``?`` when it is not given)."""
        block = self.block(code)
        if not block.has("chem_comp", item):
            raise KeyError(item)
        return block.text("chem_comp", item)

    # --- components
    def component(
        self,
        code: str,
        *,
        keep_leaving_atoms: bool = False,
        keep_hydrogens: bool = False,
        use_ideal_coord: bool = True,
    ) -> Component | None:
        """The component as Protenix's ``get_component_atom_array`` returns it (None if unusable)."""
        if code not in self._where:
            return None
        block = self.block(code)
        if "chem_comp_atom" not in block:
            return None
        n = block.nrows("chem_comp_atom")
        c = "chem_comp_atom"
        names = block.strings(c, "atom_id")
        ideal = [
            "pdbx_model_Cartn_x_ideal",
            "pdbx_model_Cartn_y_ideal",
            "pdbx_model_Cartn_z_ideal",
        ]
        model = ["model_Cartn_x", "model_Cartn_y", "model_Cartn_z"]
        first, second = (ideal, model) if use_ideal_coord else (model, ideal)

        def coords(fields: list[str]) -> np.ndarray | None:
            # biotite 1.0.1 (what Protenix runs on): a missing value (? or .) is 0.0, and the
            # fallback columns are used only when the preferred columns are absent
            if not all(block.has(c, f) for f in fields):
                return None
            xyz = np.stack([block.floats(c, f) for f in fields], axis=1)
            return np.nan_to_num(xyz, nan=0.0).astype(np.float32)

        xyz = coords(first)
        if xyz is None:
            xyz = coords(second)
        if xyz is None:
            message = "Missing coordinates for some atoms"
            raise ValueError(message)
        comp = Component(
            coord=xyz,
            chain_id=np.full(n, "", "U1"),
            res_id=np.zeros(n, np.int32),
            ins_code=np.full(n, "", "U1"),
            res_name=block.strings(c, "comp_id"),
            atom_name=names,
            element=block.strings(c, "type_symbol"),
            hetero=np.ones(n, bool),
            occupancy=np.ones(n, np.float32),
            b_factor=np.zeros(n, np.float32),
        )
        comp.set_annotation(
            "charge",
            block.ints(c, "charge", null=0)
            if block.has(c, "charge")
            else np.zeros(n, np.int32),
        )
        flag = block.strings(c, "pdbx_leaving_atom_flag")
        comp.set_annotation("leaving_atom_flag", flag == "Y")
        for item in ("alt_atom_id", "pdbx_component_atom_id"):
            comp.set_annotation(item, block.strings(c, item))
        if "chem_comp_bond" in block:
            lookup: dict[str, int] = {}
            for i, name in enumerate(names.tolist()):
                lookup.setdefault(
                    name, i
                )  # the first atom of a name, as np.where(...)[0][0]
            a1 = block.strings("chem_comp_bond", "atom_id_1").tolist()
            a2 = block.strings("chem_comp_bond", "atom_id_2").tolist()
            order = block.strings("chem_comp_bond", "value_order").tolist()
            arom = block.strings("chem_comp_bond", "pdbx_aromatic_flag").tolist()
            rows = []
            for x, y, o, f in zip(a1, a2, order, arom, strict=True):
                i, j = lookup[x], lookup[y]
                rows.append((min(i, j), max(i, j), _ORDER[o.upper(), f.upper()]))
            comp.bonds = _unique_bonds(rows)
        keep = np.ones(n, bool)
        if not keep_leaving_atoms:
            keep &= ~comp.leaving_atom_flag
        if not keep_hydrogens:
            keep &= ~np.isin(comp.element, ["H", "D"])
        if not keep.all():
            kept = comp[keep]
            out = Component(
                **{
                    k: getattr(kept, k)
                    for k in (
                        "coord",
                        "chain_id",
                        "res_id",
                        "ins_code",
                        "res_name",
                        "atom_name",
                        "element",
                        "hetero",
                        "occupancy",
                        "b_factor",
                    )
                },
                extra=kept.extra,
                bonds=kept.bonds,
            )
            comp = out
        comp.central_to_leaving_groups = _central_to_leaving(comp)
        return comp


def _unique_bonds(rows: list[tuple[int, int, int]]) -> np.ndarray:
    """Bonds as biotite's ``BondList`` holds them: one per atom pair (a later one replaces), file order."""
    seen: dict[tuple[int, int], int] = {}
    for i, j, t in rows:
        seen[i, j] = t
    ordered = list(seen.items())
    return np.array([(i, j, t) for (i, j), t in ordered], np.int32).reshape(-1, 3)


def _central_to_leaving(comp: Component) -> dict[str, list[list[str]]] | None:
    """Protenix's ``_map_central_to_leaving_groups`` on the table's bond array.

    Partners of an atom are visited in the order of the bond array, as biotite's
    ``BondList.get_bonds`` lists them.
    """
    if comp.bonds is None:
        return {}
    flag = comp.leaving_atom_flag
    rows = [(int(a), int(b)) for a, b, _ in comp.bonds.tolist()]
    out: dict[str, list[list[str]]] = defaultdict(list)
    names = comp.atom_name
    for centre in np.flatnonzero(~flag).tolist():
        partners = [b if a == centre else a for a, b in rows if centre in (a, b)]
        for leave in partners:
            if not flag[leave]:
                continue
            rows.remove((centre, leave) if (centre, leave) in rows else (leave, centre))
            group, stack = {leave}, [leave]
            while stack:
                node = stack.pop()
                for a, b in rows:
                    other = b if a == node else a if b == node else None
                    if other is not None and other not in group:
                        group.add(other)
                        stack.append(other)
            members = sorted(group)
            if not flag[members].all():
                return None
            out[names[centre]].append(names[members].tolist())
    return dict(out)
