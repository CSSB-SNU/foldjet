"""Shared CCD chemistry and Van-der-Waals radius lookups on FoldJet's native CCD index.

Used by :mod:`foldjet.data.structure.bg_biotite`, :mod:`foldjet.data.structure.aw_train_transforms`,
and :mod:`foldjet.data.structure.geom` so every model shares one CCD cache and radius table.
"""

from __future__ import annotations

import functools
from pathlib import Path

from foldjet.config import get_config
from foldjet.data.structure import bg_tables
from foldjet.data.structure.atomarray import BondType

__all__ = [
    "bonds_in_residue",
    "ccd_components_path",
    "link_type",
    "vdw_radius_protor",
    "vdw_radius_single",
]

_BOND_TYPES = {
    ("SING", "N"): BondType.SINGLE,
    ("DOUB", "N"): BondType.DOUBLE,
    ("TRIP", "N"): BondType.TRIPLE,
    ("QUAD", "N"): BondType.QUADRUPLE,
    ("SING", "Y"): BondType.AROMATIC_SINGLE,
    ("DOUB", "Y"): BondType.AROMATIC_DOUBLE,
    ("TRIP", "Y"): BondType.AROMATIC_TRIPLE,
}


def ccd_components_path() -> str:
    """Locate ``components.cif`` via FoldJetConfig or default cache paths."""
    from foldjet.runtime import paths

    candidates = [
        str(get_config().paths.ccd_cif) if get_config().paths.ccd_cif else "",
        str(paths.home() / "ccd" / "components.cif"),
        str(Path("~/data/CCD/components.cif").expanduser()),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    message = (
        "no CCD components.cif found (tried: "
        + ", ".join(c for c in candidates if c)
        + ")"
    )
    raise FileNotFoundError(message)


@functools.lru_cache(maxsize=1)
def _ccd():
    from foldjet.data.structure.ccd import CcdIndex

    return CcdIndex(ccd_components_path())


@functools.lru_cache(maxsize=4096)
def link_type(res_name: str) -> str | None:
    """``_chem_comp.type`` of a CCD code, or None when unknown."""
    code = res_name.upper()
    index = _ccd()
    if code not in index:
        return None
    block = index.block(code)
    if not block.has("chem_comp", "type"):
        return None
    return block.text("chem_comp", "type")


@functools.lru_cache(maxsize=4096)
def bonds_in_residue(res_name: str) -> dict[tuple[str, str], BondType]:
    """``{(atom1, atom2): BondType}`` of a CCD code in CCD order; empty when unknown."""
    code = res_name.upper()
    index = _ccd()
    if code not in index:
        return {}
    block = index.block(code)
    if "chem_comp_bond" not in block:
        return {}
    a1 = block.strings("chem_comp_bond", "atom_id_1").tolist()
    a2 = block.strings("chem_comp_bond", "atom_id_2").tolist()
    order = block.strings("chem_comp_bond", "value_order").tolist()
    arom = block.strings("chem_comp_bond", "pdbx_aromatic_flag").tolist()
    return {
        (x, y): _BOND_TYPES[(o, f)]
        for x, y, o, f in zip(a1, a2, order, arom, strict=True)
    }


@functools.lru_cache(maxsize=4096)
def _elements_in_residue(res_name: str) -> dict[str, str]:
    index = _ccd()
    if res_name not in index:
        return {}
    block = index.block(res_name)
    if "chem_comp_atom" not in block:
        return {}
    names = block.strings("chem_comp_atom", "atom_id").tolist()
    elems = block.strings("chem_comp_atom", "type_symbol").tolist()
    return {n: e.upper() for n, e in zip(names, elems, strict=True)}


_protor_cache: dict[str, dict[str, float | None]] = {}


def vdw_radius_single(element: str) -> float | None:
    """Mantina et al. Van-der-Waals radius of an element, None when unknown."""
    return bg_tables.VDW_SINGLE.get(element.upper())


def _calculate_protor_radii(res_name: str) -> dict[str, float | None]:
    elements = _elements_in_residue(res_name)
    groups: dict[str, object] = {}
    for atom1, atom2 in bonds_in_residue(res_name):
        for main, other in ((atom1, atom2), (atom2, atom1)):
            element = elements[main]
            if element in ("H", "D"):
                continue
            if element not in ("C", "N", "O", "S"):
                groups[main] = ()
                continue
            group = groups.get(main, [element, 0, 0])
            group[1] += 1  # type: ignore[index]
            if elements[other] in ("H", "D"):
                group[2] += 1  # type: ignore[index]
            groups[main] = group
    return {
        atom: bg_tables.PROTOR_RADII.get(tuple(group)) for atom, group in groups.items()
    }  # type: ignore[arg-type]


def vdw_radius_protor(res_name: str, atom_name: str) -> float | None:
    """ProtOr radius of a heavy atom (bonded hydrogens included), from CCD bonds."""
    res_name = res_name.upper()
    if atom_name[0] == "H":
        message = f"Calculating the ProtOr radius for the hydrogen atom '{atom_name}' is not meaningful"
        raise ValueError(message)
    radii = _protor_cache.get(res_name)
    if radii is None:
        radii = _protor_cache[res_name] = _calculate_protor_radii(res_name)
    if atom_name not in radii:
        message = f"Residue '{res_name}' does not contain an atom named '{atom_name}'"
        raise KeyError(message)
    return radii.get(atom_name)
