"""Components defined inside a structure file (``chem_comp_atom`` / ``chem_comp_bond``) against the component dictionary.

The reference parser registers every file-defined component that has bond rows (or a single atom) as a template that
replaces the dictionary entry for that parse.  When the file's atoms (names, elements, order, charges) and bonds equal
the dictionary entry, the registered template behaves exactly as the dictionary entry, so nothing needs registering.
A file component that differs from the dictionary (or is not in it) needs the registry: that is raised by name.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def file_component_differences(block: Any) -> list[str]:
    """Codes of file-defined components (the ones the reference would register) that differ from the dictionary."""
    from foldjet.data.structure.aw_funcs import (
        _BOND_ORDER,
        _bonds_in_residue,
    )
    from foldjet.data.structure.aw_prep import _base_template

    c = "chem_comp_atom"
    if c not in block:
        return []
    comp = block.strings(c, "comp_id")
    atom = block.strings(c, "atom_id")
    elem = block.strings(c, "type_symbol") if block.has(c, "type_symbol") else None
    charge = block.floats(c, "charge") if block.has(c, "charge") else None
    bonds: dict[str, dict] = {}
    if "chem_comp_bond" in block:
        b = "chem_comp_bond"
        for code, x, y, o, f in zip(
            block.strings(b, "comp_id"),
            block.strings(b, "atom_id_1"),
            block.strings(b, "atom_id_2"),
            block.strings(b, "value_order"),
            block.strings(b, "pdbx_aromatic_flag"),
            strict=True,
        ):
            bonds.setdefault(code, {})[tuple(sorted((x, y)))] = _BOND_ORDER.get(
                (o.upper(), f), 0
            )
    order = np.argsort(comp, kind="stable")
    sc = comp[order]
    cuts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1], True])
    out = []
    for lo, hi in zip(cuts[:-1].tolist(), cuts[1:].tolist(), strict=True):
        code = str(sc[lo])
        rows = np.sort(order[lo:hi])
        if len(rows) > 1 and code not in bonds:
            continue  # not registered by the reference (no bond rows): the dictionary entry stays
        t = _base_template(code.upper())
        if t is None:
            continue  # registered for the parse by ``registered_components``
        if t.atom_name.tolist() != atom[rows].tolist():
            out.append(f"{code} (atoms)")
        elif elem is not None and t.element.tolist() != elem[rows].tolist():
            out.append(f"{code} (elements)")
        elif charge is not None and not np.array_equal(
            np.nan_to_num(charge[rows]).astype(np.int8), t.charge
        ):
            out.append(f"{code} (charges)")
        else:
            ref = {
                tuple(sorted(k)): v for k, v in _bonds_in_residue(code.upper()).items()
            }
            if ref != bonds.get(code, {}):
                out.append(f"{code} (bonds)")
    return out


# --------------------------------------------------------------------------- registering components that are not in the dictionary
def _quote(v: str) -> str:
    if v and not any(ch in v for ch in " \t'\"#;_$[]") and v[0] not in "?.":
        return v
    if "'" not in v:
        return f"'{v}'"
    return f'"{v}"'


def _category_text(name: str, columns: dict[str, np.ndarray], rows: np.ndarray) -> str:
    keys = list(columns)
    out = ["loop_", *[f"_{name}.{k}" for k in keys]]
    cols = [columns[k][rows] for k in keys]
    out.extend(" ".join(_quote(str(c[i])) for c in cols) for i in range(len(rows)))
    return "\n".join(out) + "\n"


class _LazyColumns:
    """The columns of one category of the input file, read when asked for."""

    def __init__(self, block: Any, category: str) -> None:
        self._block, self._category = block, category
        self._names = block.items(category)
        self._read: dict[str, np.ndarray] = {}

    def __contains__(self, item: object) -> bool:
        return item in self._names

    def __iter__(self):
        return iter(self._names)

    def __getitem__(self, item: str) -> np.ndarray:
        if item not in self._read:
            self._read[item] = self._block.strings(self._category, item)
        return self._read[item]


_EXTRA_COLUMNS = (
    "pdbx_stereo_config",
    "pdbx_aromatic_flag",
    "pdbx_leaving_atom_flag",
    "pdbx_backbone_atom_flag",
    "pdbx_n_terminal_atom_flag",
    "pdbx_c_terminal_atom_flag",
    "alt_atom_id",
)


def _merged_with_dictionary(
    code: str, rows: np.ndarray, atom_cols: dict[str, np.ndarray]
) -> bytes | None:
    """A dictionary component whose file definition authors other annotation columns: the dictionary entry with those columns replaced."""
    from foldjet.data.structure.aw_ccd import ccd_index

    d = ccd_index().block(code.upper())
    c = "chem_comp_atom"
    lower = {k.lower(): k for k in d.items(c)}
    replaced: dict[str, np.ndarray] = {}
    for item in _EXTRA_COLUMNS:
        if item not in atom_cols:
            continue
        mine = atom_cols[item][rows]
        key = lower.get(item.lower())
        if key is None or not np.array_equal(d.strings(c, key), mine):
            replaced[key or item] = mine
    if not replaced:
        return None
    cols = {k: d.strings(c, k) for k in d.items(c)}
    cols.update(replaced)
    text = f"data_{code}\n"
    cc = (
        {k: d.text("chem_comp", k) for k in d.items("chem_comp")}
        if "chem_comp" in d
        else {"id": code}
    )
    text += "".join(
        f"_chem_comp.{k} {_quote(v.strip().strip(chr(39)).strip(chr(34)))}\n"
        for k, v in cc.items()
    )
    text += _category_text(c, cols, np.arange(len(next(iter(cols.values())))))
    if "chem_comp_bond" in d:
        bc = {k: d.strings("chem_comp_bond", k) for k in d.items("chem_comp_bond")}
        text += _category_text(
            "chem_comp_bond", bc, np.arange(len(next(iter(bc.values()))))
        )
    return text.encode()


def custom_component_blocks(block: Any) -> dict[str, bytes]:
    """CIF text of each file-defined component the reference registers that has no dictionary entry."""
    from foldjet.data.structure import aw_ccd
    from foldjet.data.structure.aw_prep import (
        _base_template,
        _custom_missing,
    )

    c = "chem_comp_atom"
    aw_ccd.CUSTOM_ONLY.clear()
    if c not in block:
        return {}
    comp = block.strings(c, "comp_id")
    bonds_present = (
        set(block.strings("chem_comp_bond", "comp_id").tolist())
        if "chem_comp_bond" in block
        else set()
    )
    types = {}
    if "chem_comp" in block and block.has("chem_comp", "type"):
        types = dict(
            zip(
                block.strings("chem_comp", "id").tolist(),
                block.strings("chem_comp", "type").tolist(),
                strict=True,
            )
        )
    atom_cols = _LazyColumns(block, c)
    bond_cols = (
        _LazyColumns(block, "chem_comp_bond") if "chem_comp_bond" in block else {}
    )
    out: dict[str, bytes] = {}
    for code in dict.fromkeys(comp.tolist()):
        rows = np.flatnonzero(comp == code)
        if len(rows) > 1 and code not in bonds_present:
            continue
        if _base_template(code.upper()) is not None:
            merged = _merged_with_dictionary(code, rows, atom_cols)
            if merged is not None:
                out[code] = merged
            continue
        aw_ccd.CUSTOM_ONLY.add(code)
        if "type_symbol" not in atom_cols:
            raise _custom_missing(f"file component {code} without type_symbol")
        if code not in types:
            raise _custom_missing(
                f"file component {code} without a chem_comp type (the reference infers one from the atom names)"
            )
        text = f"data_{code}\n_chem_comp.id {_quote(code)}\n_chem_comp.type {_quote(types[code])}\n"
        text += _category_text(c, atom_cols, rows)
        if code in bonds_present:
            text += _category_text(
                "chem_comp_bond",
                bond_cols,
                np.flatnonzero(bond_cols["comp_id"] == code),
            )
        out[code] = text.encode()
    return out


_CACHED = (
    ("aw_ccd", "get_chem_comp_type"),
    ("aw_funcs", "_ccd_atom_order"),
    ("aw_funcs", "_bonds_in_residue"),
    ("aw_link", "polymerization_atoms"),
    ("aw_link", "leaving_bond_type"),
    ("aw_prep", "_base_template"),
    ("aw_prep", "leaving_groups"),
    ("aw_prep", "_atom_names"),
    ("aw_prep", "_comp_info"),
    ("aw_prep", "_missing_of"),
)


def _clear_component_caches() -> None:
    import importlib

    for mod, fn in _CACHED:
        f = getattr(importlib.import_module(f"foldjet.data.structure.{mod}"), fn, None)
        if hasattr(f, "cache_clear"):
            f.cache_clear()
    import foldjet.data.structure.aw_funcs as F

    F._DEFAULTS_CACHE.clear()


class registered_components:  # noqa: N801
    """Scope in which the file's own components (not in the dictionary) answer the component lookups."""

    def __init__(self, texts: dict[str, bytes]) -> None:
        self.texts = texts

    def __enter__(self) -> None:
        if self.texts:
            from foldjet.data.structure import aw_ccd
            from foldjet.data.structure.io import read_cif_block

            aw_ccd.CUSTOM.update(
                {code: read_cif_block(t) for code, t in self.texts.items()}
            )
            _clear_component_caches()

    def __exit__(self, *exc: object) -> None:
        if self.texts:
            from foldjet.data.structure import aw_ccd

            aw_ccd.CUSTOM.clear()
            aw_ccd.CUSTOM_ONLY.clear()
            _clear_component_caches()


# --------------------------------------------------------------------------- analysis cached by the text of the file's component definitions
_ANALYSIS: dict[bytes, tuple[list[str], dict[str, bytes], set[str], Any]] = {}


def _definitions_key(block: Any) -> bytes:
    """Digest of the text of the file's chem_comp / chem_comp_atom / chem_comp_bond categories (b'' when it has none)."""
    from hashlib import blake2b

    buf = block._buf.array
    h = blake2b(digest_size=16)
    found = False
    for cat in ("chem_comp", "chem_comp_atom", "chem_comp_bond"):
        if cat not in block:
            h.update(b"-")
            continue
        items = block.items(cat)
        first, last = block.spans(cat, items[0]), block.spans(cat, items[-1])
        if not len(first):
            h.update(b"-")
            continue
        found = True
        lo = int(first[0]["off"])
        hi = int(last[-1]["off"]) + (int(last[-1]["len"]) & 0x3FFFFFFF) + 2
        h.update(b"|" + cat.encode() + b"|")
        h.update(buf[lo : min(hi, len(buf))].tobytes())
    return h.digest() if found else b""


def analyse_components(block: Any) -> tuple[list[str], dict[str, bytes]]:
    """``(components differing from the dictionary, texts of the components to register)``; cached by the definitions' text."""
    from foldjet.data.structure import aw_ccd

    key = _definitions_key(block)
    if key and key in _ANALYSIS:
        differ, texts, only, overrides = _ANALYSIS[key]
        block.__dict__["_bond_overrides_memo"] = overrides
        aw_ccd.CUSTOM_ONLY.clear()
        aw_ccd.CUSTOM_ONLY.update(only)
        return list(differ), dict(texts)
    differ = file_component_differences(block)
    if differ:
        return differ, {}
    texts = custom_component_blocks(block)
    if key:
        from foldjet.data.structure.aw_prep import _chem_comp_bond_overrides

        _ANALYSIS[key] = (
            list(differ),
            dict(texts),
            set(aw_ccd.CUSTOM_ONLY),
            _chem_comp_bond_overrides(block),
        )
    return differ, texts
