"""Components defined inside a structure file (``chem_comp_atom`` / ``chem_comp_bond``) against the component dictionary.

The reference parser registers every file-defined component that has bond rows (or a single atom) as a template that
replaces the dictionary entry for that parse.  When the file's atoms (names, elements, order, charges) and bonds equal
the dictionary entry, the registered template behaves exactly as the dictionary entry, so nothing needs registering.
A file component that differs from the dictionary (or is not in it) needs the registry: that is raised by name.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def file_component_differences(block: Any) -> list[str]:  # noqa: ANN401, C901
    """Codes of file-defined components (the ones the reference would register) that differ from the dictionary."""
    from foldjet.structure.aw_funcs import _BOND_ORDER, _bonds_in_residue  # noqa: PLC0415
    from foldjet.structure.aw_prep import _base_template  # noqa: PLC0415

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
        for code, x, y, o, f in zip(block.strings(b, "comp_id"), block.strings(b, "atom_id_1"), block.strings(b, "atom_id_2"),
                                    block.strings(b, "value_order"), block.strings(b, "pdbx_aromatic_flag"), strict=True):
            bonds.setdefault(code, {})[tuple(sorted((x, y)))] = _BOND_ORDER.get((o.upper(), f), 0)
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
            out.append(f"{code} (not in the dictionary)")
            continue
        if t.atom_name.tolist() != atom[rows].tolist():
            out.append(f"{code} (atoms)")
        elif elem is not None and t.element.tolist() != elem[rows].tolist():
            out.append(f"{code} (elements)")
        elif charge is not None and not np.array_equal(np.nan_to_num(charge[rows]).astype(np.int8), t.charge):
            out.append(f"{code} (charges)")
        else:
            ref = {tuple(sorted(k)): v for k, v in _bonds_in_residue(code.upper()).items()}
            if ref != bonds.get(code, {}):
                out.append(f"{code} (bonds)")
    return out
