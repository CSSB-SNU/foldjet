"""Covalent link chemistry for the native parse: struct_conn bonds, link orders, leaving groups, valence repair.

This follows the behaviour of the reference preparation step by step: bonds between residues (peptide / phosphodiester
links and ``struct_conn`` rows) displace the leaving groups of the linking atoms, restore the bond order a leaving
double bond carried, repair over-valent atoms (carbons, heteroatoms) and assign the formal charges of the link
products.  Valence checks use a table generated from RDKit's valence rules (``aw_link_tables.json``, an offline
export, so RDKit is not needed at run time); hydrogens are explicit atoms (the ``nhyd`` bookkeeping of the
hydrogen-removal policy is not supported and raises).
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import numpy as np

from foldjet.data.structure import _aw_constants as K
from foldjet.data.structure.atomarray import AtomArray, BondList, BondType

_T = json.loads((Path(__file__).parent / "aw_link_tables.json").read_text())
_ORDER_OF_TYPE = np.array(
    [1, 1, 2, 3, 4, 1, 2, 3, 0, 1], np.int64
)  # by BondType value (COORDINATION counts none, AROMATIC one)
_HYD = tuple(K.HYDROGEN_LIKE_SYMBOLS)
_HYD_FIRST = frozenset(s[0] for s in _HYD)
_COORD = int(BondType.COORDINATION)
LINK_PRODUCT_CHARGES = {
    ("B", 0, 4): -1,
    ("C", 1, 4): 0,
    ("N", 0, 4): 1,
    ("O", -1, 2): 0,
    ("O", 0, 1): -1,
    ("P", 0, 4): 1,
    ("S", 0, 3): 1,
    ("SE", 0, 1): -1,
    ("SE", 0, 3): 1,
}


def _unsupported(what: str) -> NotImplementedError:
    return NotImplementedError(
        f"native parse: {what} is not implemented (the input needs it; no fallback)"
    )


# --------------------------------------------------------------------------- small helpers
def valid_valence(element: str, charge: int, valence: int) -> bool:
    """Whether an isolated atom with ``valence`` hydrogens and ``charge`` has no radical electrons."""
    return int(valence) in _T["valid"].get(f"{str(element).upper()}|{int(charge)}", ())


def default_valence(element: str) -> int:
    return int(_T["default"].get(str(element).upper(), -1))


def bond_degree(atoms: AtomArray) -> np.ndarray:
    """Sum of bond orders per atom (coordination bonds count nothing)."""
    b = atoms.bonds.as_array()
    deg = np.zeros(len(atoms))
    if len(b):
        np.add.at(deg, b[:, 0], _ORDER_OF_TYPE[b[:, 2]])
        np.add.at(deg, b[:, 1], _ORDER_OF_TYPE[b[:, 2]])
    return deg


def _neighbors(bonds: np.ndarray, idx: int) -> np.ndarray:
    return np.concatenate([bonds[bonds[:, 0] == idx, 1], bonds[bonds[:, 1] == idx, 0]])


def bonded_hydrogens(atoms: AtomArray, idx: int) -> np.ndarray:
    nb = atoms.bonds.get_bonds(idx)[0].astype(np.int64)
    return nb[np.isin(atoms.element[nb], _HYD)]


def residue_positions(atoms: AtomArray) -> np.ndarray:
    starts = atoms.get_residue_starts(add_exclusive_stop=True)
    return np.repeat(np.arange(len(starts) - 1), np.diff(starts))


def inter_residue_bonds(atoms: AtomArray) -> np.ndarray:
    """Covalent bond rows between different residues (chain, residue id, insertion code, transformation)."""
    b = atoms.bonds.as_array()
    b = b[b[:, 2] != _COORD]
    ident = ["chain_id", "res_id", "ins_code"] + (
        ["transformation_id"]
        if "transformation_id" in atoms.get_annotation_categories()
        else []
    )
    inter = np.zeros(len(b), bool)
    for f in ident:
        v = atoms.get_annotation(f)
        inter |= v[b[:, 0]] != v[b[:, 1]]
    return b[inter]


def inter_residue_atom_mask(atoms: AtomArray) -> np.ndarray:
    mask = np.zeros(len(atoms), bool)
    mask[np.unique(inter_residue_bonds(atoms)[:, :2])] = True
    return mask


def _set_bond(atoms: AtomArray, i: int, j: int, bond_type: int) -> None:
    atoms.bonds.remove_bond(int(i), int(j))
    atoms.bonds.add_bond(int(i), int(j), int(bond_type))


def _drop_atoms(atoms: AtomArray, removed: set[int]) -> AtomArray:
    if not removed:
        return atoms
    keep = np.ones(len(atoms), bool)
    keep[list(removed)] = False
    return atoms[keep]


# --------------------------------------------------------------------------- components
def _template(code: str) -> AtomArray | None:
    from foldjet.data.structure.aw_prep import _base_template

    return _base_template(code)


def chem_type(code: str) -> str:
    from foldjet.data.structure.aw_ccd import get_chem_comp_type

    try:
        return get_chem_comp_type(str(code))
    except KeyError:
        return "OTHER"


def _chain_type_of_type(cct: str) -> Any:
    from foldjet.data.structure.aw_providers import ChainType

    return ChainType[_T["chem_type_to_chain"].get(cct, "OTHER_POLYMER")]


def _derive_polymerization_atoms(
    t: AtomArray, expected: tuple[str, str]
) -> tuple[str | None, str | None]:
    from foldjet.data.structure.aw_funcs import infer_elements

    if t.bonds is None or "is_leaving_atom" not in t.get_annotation_categories():
        return None, None
    leaving = t.is_leaving_atom
    if not leaving.any():
        return None, None
    heavy = ~np.isin(t.element, _HYD)
    b = t.bonds.as_array()
    i, j = b[:, 0], b[:, 1]
    nbrs = np.concatenate([j[leaving[i] & ~leaving[j]], i[leaving[j] & ~leaving[i]]])
    cand = np.unique(nbrs[heavy[nbrs]])
    sides = [cand[t.element[cand] == el] for el in infer_elements(np.array(expected))]
    exiting, entering = (str(t.atom_name[s[0]]) if len(s) == 1 else None for s in sides)
    return exiting, entering


@functools.lru_cache(maxsize=4096)
def polymerization_atoms(
    res_name: str, chain_type: Any = None
) -> tuple[str | None, str | None]:
    """``(leaving atom, entering atom)`` of a component's polymer link: the canonical pair of its type when the
    component carries those atoms, else its override, else the atoms bonded to the leaving group.
    """
    from foldjet.data.structure.aw_providers import ChainTypeInfo

    cct = chem_type(res_name)
    canonical = K.CHEM_TYPE_POLYMERIZATION_ATOMS.get(cct)
    if canonical is None:
        canonical = ChainTypeInfo.ATOMS_AT_POLYMER_BOND.get(_chain_type_of_type(cct))
    if canonical is None:
        canonical = ChainTypeInfo.ATOMS_AT_POLYMER_BOND.get(chain_type)
    if canonical is None:
        return None, None
    t = _template(res_name)
    if t is None:
        return tuple(canonical)
    present = set(t.atom_name.tolist())
    if set(canonical) <= present:
        return tuple(canonical)
    override = K.CCD_POLYMERIZATION_ATOM_OVERRIDES.get(res_name.upper())
    if override is not None:
        return tuple(override)
    derived = _derive_polymerization_atoms(t, tuple(canonical))
    return tuple(
        found if found is not None else (canon if canon in present else None)
        for canon, found in zip(canonical, derived, strict=True)
    )


def leaving_groups(code: str) -> dict[str, tuple[tuple[str, ...], ...]]:
    from foldjet.data.structure.aw_prep import leaving_groups as lg

    return lg(code)


@functools.lru_cache(maxsize=4096)
def leaving_bond_type(code: str, atom_name: str) -> int | None:
    """Bond type (when not single) between a parent atom and its leaving group, else ``None``."""
    groups = leaving_groups(code)
    if atom_name not in groups:
        return None
    t = _template(code)
    if t is None:
        return None
    names = t.atom_name
    hit = np.flatnonzero(names == atom_name)
    if not len(hit):
        return None
    idx = int(hit[0])
    leaving = {n for g in groups[atom_name] for n in g}
    for a1, a2, bt in t.bonds.as_array().tolist():
        if idx not in (a1, a2):
            continue
        nb = a2 if a1 == idx else a1
        if names[nb] in leaving and bt != int(BondType.SINGLE):
            return int(bt)
    return None


# --------------------------------------------------------------------------- link orders
def infer_link_order(
    atoms: AtomArray, a1: int, a2: int, *, allow_missing_templates: bool = False
) -> int:
    """Bond order of a link between two atoms whose order the file does not give."""
    partners = [(str(atoms.res_name[i]), str(atoms.atom_name[i])) for i in (a1, a2)]
    cats = atoms.get_annotation_categories()
    same_residue = all(
        atoms.get_annotation(k)[a1] == atoms.get_annotation(k)[a2]
        for k in ("chain_id", "res_id", "ins_code", "res_name", "transformation_id")
        if k in cats
    )
    order = max((int(leaving_bond_type(*p) or 1) for p in partners), default=1)
    for res_name, atom_name in partners:
        t = _template(res_name)
        if t is None:
            if allow_missing_templates:
                return int(BondType.ANY)
            message = f"Cannot infer link order for {partners}: missing CCD template for {res_name}"
            raise ValueError(message)
        match = np.flatnonzero(t.atom_name == atom_name)
        if len(match) != 1 or t.bonds is None:
            message = f"Cannot infer link order for {partners}: missing CCD atom/bonds for {res_name}/{atom_name}"
            raise ValueError(message)
        nbrs, types = t.bonds.get_bonds(int(match[0]))
        nbrs, types = nbrs.astype(np.int64), types.astype(np.int64)
        if same_residue:
            existing = types[t.atom_name[nbrs] == partners[1][1]]
            if len(existing):
                return int(existing[0])
        if order == 1:
            continue
        orders = _ORDER_OF_TYPE[types]
        leaving = {n for g in leaving_groups(res_name).get(atom_name, ()) for n in g}
        retained = ~np.isin(t.element[nbrs], _HYD) & ~np.isin(
            t.atom_name[nbrs], list(leaving)
        )
        retained_valence = int(orders[retained].sum())
        element = str(t.element[match[0]])
        capacity = max(int(orders.sum()), default_valence(element)) - retained_valence
        if capacity < order and valid_valence(
            element, int(t.charge[match[0]]), retained_valence + order
        ):
            capacity = order
        order = min(order, capacity)
    if order < 1:
        message = f"Cannot infer link order for {partners}: retained heavy-atom bonds leave no valence; provide explicit product connectivity"
        raise ValueError(message)
    return order


# --------------------------------------------------------------------------- struct_conn
_STRUCT_CONN_TYPES = frozenset({"covale", "disulf", "metalc"})
_ORDER_WORDS = {"sing": 1, "doub": 2, "trip": 3, "quad": 4}


def struct_conn_bonds(
    atoms: AtomArray,
    block: Any,
    add_types: tuple[str, ...],
    policy: str,
    *,
    allow_missing_templates: bool,
) -> BondList:
    """Bonds from ``struct_conn`` rows of the requested types (identity symmetry only) matched to atoms by label ids."""
    bad = set(add_types) - _STRUCT_CONN_TYPES
    if bad:
        message = f"Invalid bond type(s) provided: {bad}! Valid bond types are: {_STRUCT_CONN_TYPES}"
        raise ValueError(message)
    n_atoms = len(atoms)
    if "struct_conn" not in block:
        return BondList(n_atoms)
    sc = "struct_conn"
    items = {x.lower() for x in block.items(sc)}

    def col(name: str) -> np.ndarray | None:
        return block.strings(sc, name) if name.lower() in items else None

    conn = col("conn_type_id")
    mask = np.isin(conn, add_types)
    for p in (1, 2):
        sym = col(f"ptnr{p}_symmetry")
        if sym is not None:
            mask &= sym.astype(str) == "1_555"
    if not mask.any():
        return BondList(n_atoms)
    if policy != "keep":
        raise _unsupported(f"struct_conn_distance_policy={policy!r}")
    rows = np.flatnonzero(mask)
    f = {
        k: (col(k)[rows] if col(k) is not None else None)
        for k in (
            "conn_type_id",
            "pdbx_value_order",
            "ptnr1_transformation_id",
            "ptnr2_transformation_id",
            "pdbx_ptnr1_label_alt_id",
            "pdbx_ptnr2_label_alt_id",
        )
    }
    cats = atoms.get_annotation_categories()
    use_tid = (
        "transformation_id" in cats
        and f["ptnr1_transformation_id"] is not None
        and f["ptnr2_transformation_id"] is not None
    )
    use_alt = "label_alt_id" in cats and (
        f["pdbx_ptnr1_label_alt_id"] is not None
        or f["pdbx_ptnr2_label_alt_id"] is not None
    )
    idx = []
    for p in (1, 2):
        q = [
            block.strings(sc, f"ptnr{p}_label_asym_id")[rows],
            block.strings(sc, f"ptnr{p}_label_comp_id")[rows],
        ]
        seq = block.strings(sc, f"ptnr{p}_label_seq_id")[rows]
        if f"ptnr{p}_auth_seq_id" in items:
            seq = np.where(
                seq == ".", block.strings(sc, f"ptnr{p}_auth_seq_id")[rows], seq
            )
        else:
            seq = np.where(seq == ".", "", seq)
        q += [seq, block.strings(sc, f"ptnr{p}_label_atom_id")[rows]]
        # only atoms that can match some row (chain, component and atom name all occur in the rows) enter the lookup table
        cand_idx = np.flatnonzero(
            np.isin(atoms.chain_id, np.unique(q[0]))
            & np.isin(atoms.res_name, np.unique(q[1]))
            & np.isin(atoms.atom_name, np.unique(q[3]))
        )
        r = [
            atoms.chain_id[cand_idx],
            atoms.res_name[cand_idx],
            atoms.res_id[cand_idx].astype(str),
            atoms.atom_name[cand_idx],
        ]
        if use_alt:
            a = f[f"pdbx_ptnr{p}_label_alt_id"]
            a = (
                np.where(np.isin(a, (".", "?", " ")), "", a)
                if a is not None
                else np.full(len(rows), "")
            )
            q.append(a)
            ref_alt = atoms.label_alt_id[cand_idx].copy()
            ref_alt[np.isin(ref_alt, (".", "?", " "))] = ""
            r.append(ref_alt)
        if use_tid:
            q.append(f[f"ptnr{p}_transformation_id"].astype(str))
            r.append(atoms.transformation_id[cand_idx].astype(str))
        table = {
            key: int(i)
            for key, i in zip(
                zip(*[x.tolist() for x in r], strict=True),
                cand_idx.tolist(),
                strict=True,
            )
        }
        idx.append(
            np.array(
                [
                    table.get(key, -1)
                    for key in zip(*[x.tolist() for x in q], strict=True)
                ],
                dtype=np.int64,
            )
        )
    idx1, idx2 = idx
    valid = (idx1 != -1) & (idx2 != -1)
    out = np.zeros((len(rows), 3), np.int64)
    for i in np.flatnonzero(valid).tolist():
        if f["conn_type_id"][i] == "metalc":
            out[i, 2] = _COORD
            continue
        order = (
            str(f["pdbx_value_order"][i]) if f["pdbx_value_order"] is not None else "?"
        )
        if order in _ORDER_WORDS:
            out[i, 2] = _ORDER_WORDS[order]
        elif order in ("?", ".", ""):
            out[i, 2] = infer_link_order(
                atoms,
                int(idx1[i]),
                int(idx2[i]),
                allow_missing_templates=allow_missing_templates,
            )
        else:
            message = f"Unsupported struct_conn bond order: {order!r}"
            raise ValueError(message)
    out[:, 0], out[:, 1] = idx1, idx2
    return BondList(n_atoms, out[valid]) if valid.any() else BondList(n_atoms)


# --------------------------------------------------------------------------- polymer links
def validate_polymer_bond(
    atoms: AtomArray, i: int, j: int, degree: np.ndarray, cache: dict
) -> None:
    for idx in (i, j):
        res_name = str(atoms.res_name[idx])
        groups = cache.setdefault(res_name, leaving_groups(res_name))
        expected = K.DEFAULT_VALENCE.get(atoms.element[idx], 0) + int(atoms.charge[idx])
        has_h = len(bonded_hydrogens(atoms, int(idx)))
        if (
            degree[idx] >= expected
            and not groups.get(str(atoms.atom_name[idx]))
            and not has_h
        ):
            message = f"Cannot infer polymer bond at {res_name}/{atoms.atom_name[idx]}: no free valence or declared leaving group"
            raise ValueError(message)


# --------------------------------------------------------------------------- valence repair
def _is_overvalent(atoms: AtomArray, idx: int, degree: np.ndarray) -> bool:
    expected = K.DEFAULT_VALENCE.get(atoms.element[idx])
    if expected is not None and atoms.element[idx] != "C":
        expected += int(atoms.charge[idx])
    return expected is not None and degree[idx] > expected


def _has_valid_valence(atoms: AtomArray, idx: int) -> bool:
    _, types = atoms.bonds.get_bonds(idx)
    valence = int(sum(int(_ORDER_OF_TYPE[int(t)]) for t in types))
    return valid_valence(str(atoms.element[idx]), int(atoms.charge[idx]), valence)


def _displace_hydrogens(
    atoms: AtomArray, idx: int, count: int, removed: set[int]
) -> int:
    explicit = bonded_hydrogens(atoms, idx)
    if len(explicit):
        explicit = explicit[
            np.argsort(np.isfinite(atoms.coord[explicit]).all(axis=-1), kind="stable")
        ]
    explicit = explicit[:count]
    for h in explicit:
        atoms.bonds.remove_bond(idx, int(h))
        removed.add(int(h))
    return len(explicit)


def _lower_multiple_bond(
    atoms: AtomArray,
    idx: int,
    degree: np.ndarray,
    need_overvalent: bool,
    impacted: np.ndarray,
) -> bool:
    partners, types = atoms.bonds.get_bonds(idx)
    res = residue_positions(atoms)
    for partner, bt in zip(partners.tolist(), types.tolist(), strict=True):
        order = int(_ORDER_OF_TYPE[bt])
        over = _is_overvalent(atoms, partner, degree)
        if (
            order <= 1
            or atoms.element[partner] not in ("C", "N")
            or res[partner] != res[idx]
            or (need_overvalent and not over)
        ):
            continue
        if not over:
            element = str(atoms.element[partner])
            if (element == "C" and order != 2) or not _has_valid_valence(
                atoms, partner
            ):
                continue
            # a donor with an implicit hydrogen would pass it on; only possible with the nhyd bookkeeping, which is unsupported
            continue
        atoms.bonds.remove_bond(idx, partner)
        atoms.bonds.add_bond(idx, partner, order - 1)
        degree[[idx, partner]] -= 1
        impacted[[idx, partner]] = True
        return True
    return False


def _maybe_fix_overvalent_carbon(
    atoms: AtomArray,
    idx: int,
    degree: np.ndarray,
    removed: set[int],
    impacted: np.ndarray,
) -> list[int]:
    partners, types = atoms.bonds.get_bonds(idx)
    partners, types = partners.astype(np.int64), types.astype(np.int64)
    if _displace_hydrogens(atoms, idx, 1, removed):
        degree[idx] -= 1
        return []
    res = residue_positions(atoms)
    own = res[partners] == res[idx]
    heavy = ~np.isin(atoms.element, _HYD)
    carbonyl = np.any(
        own & (atoms.element[partners] == "O") & (types == int(BondType.DOUBLE))
    )
    if carbonyl and (~own & (types != _COORD)).any():
        for partner in partners[own & (types == int(BondType.SINGLE))].tolist():
            nb, _ = atoms.bonds.get_bonds(partner)
            if (
                atoms.element[partner] == "N"
                and np.isnan(atoms.coord[partner]).any()
                and heavy[nb.astype(np.int64)].sum() == 1
            ):
                return [partner, *bonded_hydrogens(atoms, partner).tolist()]
    for oxygen, bt in zip(partners.tolist(), types.tolist(), strict=True):
        if atoms.element[oxygen] == "O" and bt == int(BondType.DOUBLE):
            _set_bond(atoms, idx, oxygen, BondType.SINGLE)
            atoms.charge[oxygen] = -1
            degree[[idx, oxygen]] -= 1
            impacted[oxygen] = True
            return []
    _lower_multiple_bond(atoms, idx, degree, False, impacted)
    return []


def _restore_leaving_bond_orders(atoms: AtomArray) -> AtomArray:
    inter = inter_residue_bonds(atoms)
    orders = _ORDER_OF_TYPE[inter[:, 2]] if len(inter) else np.zeros(0, np.int64)
    gained = (
        np.bincount(
            inter[:, :2].ravel(), weights=np.repeat(orders, 2), minlength=len(atoms)
        )
        if len(inter)
        else np.zeros(len(atoms))
    )
    degree = bond_degree(atoms)
    res = residue_positions(atoms)
    removed: set[int] = set()
    for idx in np.flatnonzero(gained).tolist():
        key = (str(atoms.res_name[idx]), str(atoms.atom_name[idx]))
        lt = leaving_bond_type(*key)
        lost = int(_ORDER_OF_TYPE[lt]) if lt is not None else 0
        if lost <= gained[idx]:
            continue
        t = _template(key[0])
        if t is None:
            message = f"Failed to load the template of {key[0]}"
            raise ValueError(message)
        expected = float(bond_degree(t)[t.atom_name == key[1]][0])
        for _ in range(min(int(lost - gained[idx]), int(expected - degree[idx]))):
            nbrs, types = atoms.bonds.get_bonds(idx)
            nbrs, types = nbrs.astype(np.int64), types.astype(np.int64)
            cands = []
            for nb in nbrs[
                (types == int(BondType.SINGLE))
                & (res[nbrs] == res[idx])
                & np.isin(atoms.element[nbrs], ("O", "S", "N"))
            ].tolist():
                bonded, _ = atoms.bonds.get_bonds(nb)
                bonded = bonded.astype(np.int64)
                heavy = bonded[~np.isin(atoms.element[bonded], _HYD)]
                has_h = bool(len(bonded_hydrogens(atoms, nb)))
                charge = 0 if atoms.charge[nb] == -1 else int(atoms.charge[nb])
                element = str(atoms.element[nb])
                product_valence = int(degree[nb] + 1 - has_h)
                if (
                    heavy.tolist() == [idx]
                    and (has_h or atoms.charge[nb] == -1)
                    and valid_valence(element, charge, product_valence)
                ):
                    cands.append(
                        ((element, charge, product_valence), nb, has_h, charge)
                    )
            if not cands:
                message = f"Unsupported bond-order rearrangement at {key[0]}/{key[1]}"
                raise ValueError(message)
            if len({c[0] for c in cands}) != 1:
                message = f"Ambiguous bond-order rearrangement at {key[0]}/{key[1]}"
                raise ValueError(message)
            _, nb, has_h, charge = min(cands, key=lambda c: c[2])
            if has_h:
                _displace_hydrogens(atoms, nb, 1, removed)
            _set_bond(atoms, idx, nb, BondType.DOUBLE)
            atoms.charge[nb] = charge
            degree[idx] += 1
            degree[nb] += 1 - int(has_h)
        if degree[idx] < expected:
            message = f"Unsupported bond-order rearrangement at {key[0]}/{key[1]}: provide explicit product bond orders instead of inferring a replacement double bond"
            raise ValueError(message)
    return _drop_atoms(atoms, removed)


def _rebalance_terminal_heteroatoms(
    atoms: AtomArray, impacted: np.ndarray, degree: np.ndarray, removed: set[int]
) -> None:
    res = residue_positions(atoms)
    for linked in np.flatnonzero(impacted).tolist():
        element = str(atoms.element[linked])
        if _has_valid_valence(atoms, linked):
            continue
        nbrs, types = atoms.bonds.get_bonds(linked)
        nbrs, types = nbrs.astype(np.int64), types.astype(np.int64)
        if element in ("P", "S"):
            cands = []
            for ox in nbrs[
                (types == int(BondType.DOUBLE)) & (atoms.element[nbrs] == "O")
            ].tolist():
                onb, ot = atoms.bonds.get_bonds(ox)
                onb, ot = onb.astype(np.int64), ot.astype(np.int64)
                covalent = onb[ot != _COORD]
                if (
                    res[ox] == res[linked]
                    and covalent.tolist() == [linked]
                    and valid_valence(
                        element, int(atoms.charge[linked]), int(degree[linked] - 1)
                    )
                ):
                    cands.append((int(np.sum(ot == _COORD)), ox))
            if cands:
                _, ox = min(cands)
                _set_bond(atoms, linked, ox, BondType.SINGLE)
                atoms.charge[ox] = -1
                degree[[linked, ox]] -= 1
                impacted[ox] = True
            continue
        if element not in ("O", "S", "N"):
            continue
        cands = []
        for center in nbrs[
            (types == int(BondType.DOUBLE)) & (res[nbrs] == res[linked])
        ].tolist():
            sib, st = atoms.bonds.get_bonds(center)
            sib, st = sib.astype(np.int64), st.astype(np.int64)
            for sibling in sib[
                (st == int(BondType.SINGLE))
                & (res[sib] == res[linked])
                & (atoms.element[sib] == element)
            ].tolist():
                snb, snt = atoms.bonds.get_bonds(sibling)
                snb, snt = snb.astype(np.int64), snt.astype(np.int64)
                heavy_cov = snb[(snt != _COORD) & ~np.isin(atoms.element[snb], _HYD)]
                if heavy_cov.tolist() != [center]:
                    continue
                explicit_h = bonded_hydrogens(atoms, sibling)
                has_h = bool(len(explicit_h))
                charge = (
                    0 if atoms.charge[sibling] == -1 else int(atoms.charge[sibling])
                )
                if valid_valence(element, charge, int(degree[sibling] + 1 - has_h)):
                    signature = (int(atoms.charge[sibling]), 0, len(explicit_h))
                    coordination = int(np.sum(snt == _COORD))
                    cands.append(
                        (coordination, signature, center, sibling, has_h, charge)
                    )
        if not cands:
            continue
        coordination = min(c[0] for c in cands)
        cands = [c for c in cands if c[0] == coordination]
        if len({c[1] for c in cands}) != 1:
            continue
        _, _, center, sibling, has_h, charge = cands[0]
        if has_h:
            _displace_hydrogens(atoms, sibling, 1, removed)
        _set_bond(atoms, linked, center, BondType.SINGLE)
        _set_bond(atoms, center, sibling, BondType.DOUBLE)
        atoms.charge[sibling] = charge
        degree[linked] -= 1
        degree[sibling] += 1 - int(has_h)
        impacted[sibling] = True


def _resolve_overvalent(atoms: AtomArray) -> tuple[AtomArray, np.ndarray]:
    impacted = inter_residue_atom_mask(atoms)
    inter_atoms = np.flatnonzero(impacted)
    carbons = inter_atoms[atoms.element[inter_atoms] == "C"]
    others = inter_atoms[atoms.element[inter_atoms] != "C"]
    degree = bond_degree(atoms)
    removed: set[int] = set()
    for idx in carbons.tolist():
        if _is_overvalent(atoms, idx, degree):
            _lower_multiple_bond(atoms, idx, degree, True, impacted)
    _rebalance_terminal_heteroatoms(atoms, impacted, degree, removed)
    for idx in [*carbons.tolist(), *others.tolist()]:
        if idx in removed:
            continue
        element = atoms.element[idx]
        if (
            element == "S"
            and degree[idx] == 3
            and _displace_hydrogens(atoms, idx, 1, removed)
        ):
            degree[idx] -= 1
            continue
        if not _is_overvalent(atoms, idx, degree):
            continue
        displace: list[int] = []
        if element == "C":
            displace = _maybe_fix_overvalent_carbon(
                atoms, idx, degree, removed, impacted
            )
        elif element in ("N", "O"):
            excess = int(degree[idx] - K.DEFAULT_VALENCE[element] - atoms.charge[idx])
            _displace_hydrogens(atoms, idx, excess, removed)
        for gone in displace:
            nb, _ = atoms.bonds.get_bonds(gone)
            for x in nb.tolist():
                atoms.bonds.remove_bond(gone, int(x))
            removed.add(gone)
        degree = bond_degree(atoms)
    if not removed:
        return atoms, impacted
    keep = ~np.isin(np.arange(len(atoms)), list(removed))
    return atoms[keep], impacted[keep]


# --------------------------------------------------------------------------- leaving groups
def _remove_leaving_atoms(
    atoms: AtomArray, inter: np.ndarray, preserve: np.ndarray | None
) -> AtomArray:
    n = len(atoms)
    leaving = np.zeros(n, bool)
    ends = np.unique(inter[:, :2])
    link_atoms = np.zeros(n, bool)
    link_atoms[ends] = True
    polymer_link = np.zeros(n, bool)
    cats = atoms.get_annotation_categories()
    names = atoms.atom_name
    for a, b, _t in inter.tolist():
        sites = []
        for x in (a, b):
            ct = None
            if "chain_type" in cats:
                from foldjet.data.structure.aw_providers import ChainType

                ct = ChainType.as_enum(int(atoms.chain_type[x]))
            sites.append(polymerization_atoms(str(atoms.res_name[x]), ct))
        if (names[a], names[b]) in (
            (sites[0][0], sites[1][1]),
            (sites[0][1], sites[1][0]),
        ):
            polymer_link[[a, b]] = True
    cache = {rn: leaving_groups(str(rn)) for rn in np.unique(atoms.res_name[ends])}
    orders = _ORDER_OF_TYPE[inter[:, 2]]
    displaceable = np.bincount(
        inter[:, :2].ravel(), weights=np.repeat(orders, 2), minlength=n
    )
    rs = atoms.get_residue_starts(add_exclusive_stop=True)
    sizes = np.diff(rs)
    r_start, r_stop = np.repeat(rs[:-1], sizes), np.repeat(rs[1:], sizes)
    preserved_mask = (
        np.isfinite(atoms.coord).all(axis=-1)
        if preserve is None
        else np.asarray(preserve, bool)
    )
    cur = -1
    present: set[str] = set()
    preserved: set[str] = set()
    linked: set[str] = set()
    for idx in ends.tolist():
        groups = cache[atoms.res_name[idx]].get(str(atoms.atom_name[idx]), ())
        if not groups:
            continue
        s, e = int(r_start[idx]), int(r_stop[idx])
        if s != cur:
            rnames = names[s:e]
            present = set(rnames.tolist())
            preserved = set(rnames[preserved_mask[s:e]].tolist())
            linked = set(rnames[link_atoms[s:e]].tolist())
            cur = s
        attached = [g for g in groups if not present.isdisjoint(g)]
        removable = [
            g
            for g in attached
            if (polymer_link[idx] or preserved.isdisjoint(g)) and linked.isdisjoint(g)
        ]
        budget = max(0, int(displaceable[idx]) - (len(groups) - len(attached)))
        for g in removable[:budget]:
            leaving[s:e] |= np.isin(rnames, list(g))
    if leaving.any():
        b = atoms.bonds.as_array()
        parent = link_atoms
        for lc, oc in ((0, 1), (1, 0)):
            sel = b[leaving[b[:, lc]]]
            if len(sel):
                other = sel[:, oc]
                bad = ~(parent[other] | leaving[other])
                if bad.any():
                    row = sel[bad][0]
                    li, oi = row[lc], row[oc]
                    message = (
                        f"Leaving atom '{names[li]}' in residue {atoms.res_name[li]} (index {li}) is bonded to '{names[oi]}' "
                        f"(index {oi}), which is neither a parent atom making inter-residue bonds nor another leaving atom. Cannot safely remove."
                    )
                    raise ValueError(message)
        atoms = atoms[~leaving]
    return atoms


def build_link_product(
    atoms: AtomArray, preserve: np.ndarray | None = None
) -> tuple[AtomArray, np.ndarray]:
    inter = inter_residue_bonds(atoms)
    if not len(inter):
        return atoms, np.zeros(len(atoms), bool)
    atoms = _remove_leaving_atoms(atoms, inter, preserve)
    atoms = _restore_leaving_bond_orders(atoms)
    return _resolve_overvalent(atoms)


def apply_link_product_charges(atoms: AtomArray, to_update: np.ndarray) -> AtomArray:
    if not np.isin(atoms.element, _HYD).any():
        return atoms  # no hydrogens: the reference warns and leaves the charges
    idx = np.flatnonzero(to_update)
    deg = bond_degree(atoms)[idx]
    lone = idx[(deg == 1) & inter_residue_atom_mask(atoms)[idx]]
    if len(lone):
        starts = atoms.get_residue_starts(add_exclusive_stop=True)
        sizes = np.diff(starts)
        multi = lone[sizes[np.searchsorted(starts, lone, side="right") - 1] > 1]
        if len(multi):
            i = multi[0]
            message = (
                f"Atom {i} ({atoms.element[i]}, atom_name={atoms.atom_name[i]}, res_name={atoms.res_name[i]}, chain_id={atoms.chain_id[i]}, "
                f"res_id={atoms.res_id[i]}) has inter-residue bonds but no intra-residue bonds — usually a missing CCD template. "
                "Ensure the residue is not an unknown ligand (UNL) or otherwise lacking bonding information."
            )
            raise ValueError(message)
    for i, v in zip(idx.tolist(), deg.tolist(), strict=True):
        key = (str(atoms.element[i]).upper(), int(atoms.charge[i]), int(v))
        if key in LINK_PRODUCT_CHARGES:
            atoms.charge[i] = LINK_PRODUCT_CHARGES[key]
        elif key == ("O", 0, 3):
            nb, types = atoms.bonds.get_bonds(i)
            cov = nb[types != _COORD].astype(np.int64)
            if not np.any(atoms.element[cov] == "O"):
                atoms.charge[i] = 1
    return atoms


def _has_amide_bond(atoms: AtomArray, n_idx: int, bonds: np.ndarray) -> bool:
    for c in _neighbors(bonds, n_idx)[
        atoms.element[_neighbors(bonds, n_idx)] == "C"
    ].tolist():
        cn = _neighbors(bonds, c)
        for o in cn[atoms.element[cn] == "O"].tolist():
            m = ((bonds[:, 0] == c) & (bonds[:, 1] == o)) | (
                (bonds[:, 0] == o) & (bonds[:, 1] == c)
            )
            if m.any() and bonds[m][0, 2] == int(BondType.DOUBLE):
                return True
    return False


def _normalize_linked_amides(
    atoms: AtomArray, to_update: np.ndarray
) -> tuple[AtomArray, np.ndarray]:
    if not to_update.any():
        return atoms, to_update
    bonds = atoms.bonds.as_array()
    removed: set[int] = set()
    for n_idx in np.flatnonzero(
        (atoms.element == "N") & (atoms.charge == 1) & to_update
    ).tolist():
        if not _has_amide_bond(atoms, n_idx, bonds):
            continue
        if not _displace_hydrogens(atoms, n_idx, 1, removed):
            message = f"Cannot neutralize amide nitrogen {n_idx}: no removable hydrogen"
            raise ValueError(message)
        atoms.charge[n_idx] -= 1
    if removed:
        keep = np.ones(len(atoms), bool)
        keep[list(removed)] = False
        atoms, to_update = atoms[keep], to_update[keep]
    return atoms, to_update


def _validate_link_valence(atoms: AtomArray, impacted: np.ndarray) -> None:
    degree = bond_degree(atoms)
    for idx in np.flatnonzero(impacted).tolist():
        if _has_valid_valence(atoms, idx):
            continue
        if any(
            valid_valence(
                str(atoms.element[idx]), int(atoms.charge[idx]), int(degree[idx] + n_h)
            )
            for n_h in range(1, 5)
        ):
            continue
        message = (
            f"Unresolved link valence at {atoms.chain_id[idx]}/{atoms.res_id[idx]}/{atoms.res_name[idx]}/{atoms.atom_name[idx]} "
            f"(element={atoms.element[idx]}, charge={atoms.charge[idx]}, bond-order sum={degree[idx]:g})"
        )
        raise ValueError(message)


def resolve_link_chemistry_python(
    atoms: AtomArray, preserve: np.ndarray | None = None
) -> AtomArray:
    """Leaving groups, bond orders, valence repair and link-product charges for every bond between residues."""
    if "nhyd" in atoms.get_annotation_categories():
        raise _unsupported("link chemistry with implicit hydrogens (nhyd)")
    atoms, impacted = build_link_product(atoms, preserve)
    if not impacted.any():
        return atoms
    atoms = apply_link_product_charges(atoms, impacted)
    atoms, impacted = _normalize_linked_amides(atoms, impacted)
    _validate_link_valence(atoms, impacted)
    return atoms


@functools.lru_cache(maxsize=1)
def _valid_dims() -> tuple[int, int, int]:
    keys = _T["valid"]
    charges = [int(k.split("|")[1]) for k in keys]
    top = max((max(v) for v in keys.values() if v), default=0)
    return min(charges), max(charges) - min(charges) + 1, top + 1


@functools.lru_cache(maxsize=64)
def _element_tables(elements: tuple[str, ...]) -> tuple:
    """Per-element flags for the native code (``elements`` = the distinct element symbols, in id order)."""
    cmin, cspan, vw = _valid_dims()
    kinds = {"C": 1, "N": 2, "O": 3, "S": 4, "P": 5}
    ne = len(elements)
    hyd = np.array([e in _HYD for e in elements], np.int32)
    kind = np.array([kinds.get(e, 0) for e in elements], np.int32)
    defval = np.array([K.DEFAULT_VALENCE.get(e, -(2**31)) for e in elements], np.int32)
    up_o = np.array([e.upper() == "O" for e in elements], np.int32)
    vtab = np.zeros((max(ne, 1), cspan, vw), np.uint8)
    for i, e in enumerate(elements):
        for c in range(cmin, cmin + cspan):
            for v in _T["valid"].get(f"{e.upper()}|{c}", ()):
                vtab[i, c - cmin, v] = 1
    rows = [
        (i, c, d, new)
        for (el, c, d), new in LINK_PRODUCT_CHARGES.items()
        for i, e in enumerate(elements)
        if e.upper() == el
    ]
    lpc = (
        np.array(rows, np.int32).reshape(-1, 4) if rows else np.zeros((0, 4), np.int32)
    )
    return hyd, kind, defval, up_o, vtab, np.ascontiguousarray(lpc), cmin, cspan, vw


def _end_tables(atoms: AtomArray, ends: np.ndarray, name_id: dict[str, int]) -> tuple:
    """Leaving groups, restored-order data and polymer sites of the linked atoms, as flat arrays."""
    n = len(atoms)
    cats = atoms.get_annotation_categories()
    e_res = atoms.res_name[ends].tolist()
    e_atom = atoms.atom_name[ends].tolist()
    e_ct = (
        atoms.chain_type[ends].tolist() if "chain_type" in cats else [None] * len(ends)
    )
    pair_of = np.full(n, -1, np.int32)
    site0 = np.full(n, -2, np.int32)
    site1 = np.full(n, -2, np.int32)
    pairs: dict[tuple[str, str], int] = {}
    site_memo: dict[tuple[str, Any], tuple[int, int]] = {}
    grp_off = [0]
    name_off = [0]
    names: list[int] = []
    lost: list[int] = []
    expected: list[int] = []
    min_i32 = -(2**31)
    for k, (rn, an, ct) in enumerate(zip(e_res, e_atom, e_ct, strict=True)):
        pid = pairs.get((rn, an))
        if pid is None:
            pid = pairs[(rn, an)] = len(pairs)
            for g in leaving_groups(rn).get(an, ()):
                names.extend(name_id[x] for x in g if x in name_id)
                name_off.append(len(names))
            grp_off.append(len(name_off) - 1)
            lt = leaving_bond_type(rn, an)
            lost.append(int(_ORDER_OF_TYPE[lt]) if lt is not None else 0)
            exp = min_i32
            if lt is not None:
                t = _template(rn)
                if t is not None:
                    exp = int(bond_degree(t)[t.atom_name == an][0])
            expected.append(exp)
        s = site_memo.get((rn, ct))
        if s is None:
            from foldjet.data.structure.aw_providers import ChainType

            sites = polymerization_atoms(
                rn, None if ct is None else ChainType.as_enum(int(ct))
            )
            s = site_memo[(rn, ct)] = tuple(
                -1 if x is None else name_id.get(x, -2) for x in sites
            )
        i = int(ends[k])
        pair_of[i] = pid
        site0[i], site1[i] = s
    i32 = np.int32
    return (
        pair_of,
        np.array(grp_off, i32),
        np.array(name_off, i32),
        np.array(names or [0], i32),
        np.array(lost or [0], i32),
        np.array(expected or [0], i32),
        site0,
        site1,
    )


def resolve_link_chemistry(
    atoms: AtomArray, preserve: np.ndarray | None = None
) -> AtomArray:
    """Leaving groups, bond orders, valence repair and link-product charges for every bond between residues (native)."""
    from foldjet.data.structure import aw_native

    cats = atoms.get_annotation_categories()
    if "nhyd" in cats:
        raise _unsupported("link chemistry with implicit hydrogens (nhyd)")
    n = len(atoms)
    rows = np.ascontiguousarray(atoms.bonds._bonds, np.int64)
    if n == 0 or not len(rows):
        return atoms
    starts = atoms.get_residue_starts(add_exclusive_stop=True)
    first = starts[:-1]
    res = np.repeat(np.arange(len(first), dtype=np.int32), np.diff(starts))
    cols = [
        atoms.chain_id[first].tolist(),
        atoms.res_id[first].tolist(),
        atoms.ins_code[first].tolist(),
    ]
    if "transformation_id" in cats:
        cols.append(atoms.transformation_id[first].tolist())
    seen: dict[tuple, int] = {}
    ident_res = np.array(
        [seen.setdefault(key, len(seen)) for key in zip(*cols, strict=True)], np.int32
    )
    ident = np.ascontiguousarray(ident_res[res])
    inter = (rows[:, 2] != _COORD) & (ident[rows[:, 0]] != ident[rows[:, 1]])
    if not inter.any():
        return atoms
    ends = np.unique(rows[inter, :2])
    uelem, einv = np.unique(atoms.element, return_inverse=True)
    hyd, kind, defval, up_o, vtab, lpc, cmin, cspan, vw = _element_tables(
        tuple(uelem.tolist())
    )
    unames, ninv = np.unique(atoms.atom_name, return_inverse=True)
    name_id = {s: i for i, s in enumerate(unames.tolist())}
    pair_of, grp_off, name_off, grp_names, lost, expected, site0, site1 = _end_tables(
        atoms, ends, name_id
    )
    coord = atoms.coord
    finite = np.isfinite(coord).all(axis=-1)
    hasnan = np.isnan(coord).any(axis=-1)
    keep = finite if preserve is None else np.asarray(preserve, bool)
    charge = np.ascontiguousarray(atoms.charge, np.int32)
    u8 = np.uint8
    arrays = [
        rows,
        np.ascontiguousarray(einv, np.int32),
        np.ascontiguousarray(res),
        ident,
        np.ascontiguousarray(ninv, np.int32),
        charge,
        np.ascontiguousarray(finite, u8),
        np.ascontiguousarray(hasnan, u8),
        np.ascontiguousarray(keep, u8),
        hyd,
        kind,
        defval,
        up_o,
        vtab,
        lpc,
        pair_of,
        grp_off,
        name_off,
        grp_names,
        lost,
        expected,
        site0,
        site1,
    ]
    status, alive, out_rows, charge, err = aw_native.link_chemistry(
        arrays, [n, len(uelem), cmin, cspan, vw, len(lpc)]
    )
    if status:
        raise _link_error(atoms, status, err)
    atoms.charge[:] = charge.astype(atoms.charge.dtype)
    bonds = BondList(n)
    bonds._bonds = out_rows
    atoms.bonds = bonds
    return atoms if alive.all() else atoms[alive]


def _link_error(atoms: AtomArray, status: int, err: np.ndarray) -> ValueError:
    i, b, c = int(err[0]), int(err[1]), int(err[2])
    rn, an = atoms.res_name, atoms.atom_name
    if status == 1:
        li, oi = i, b
        message = (
            f"Leaving atom '{an[li]}' in residue {rn[li]} (index {li}) is bonded to '{an[oi]}' "
            f"(index {oi}), which is neither a parent atom making inter-residue bonds nor another leaving atom. Cannot safely remove."
        )
    elif status == 2:
        message = f"Failed to load the template of {rn[i]}"
    elif status == 3:
        message = f"Unsupported bond-order rearrangement at {rn[i]}/{an[i]}"
    elif status == 4:
        message = f"Ambiguous bond-order rearrangement at {rn[i]}/{an[i]}"
    elif status == 5:
        message = f"Unsupported bond-order rearrangement at {rn[i]}/{an[i]}: provide explicit product bond orders instead of inferring a replacement double bond"
    elif status == 6:
        message = (
            f"Atom {b} ({atoms.element[i]}, atom_name={an[i]}, res_name={rn[i]}, chain_id={atoms.chain_id[i]}, "
            f"res_id={atoms.res_id[i]}) has inter-residue bonds but no intra-residue bonds — usually a missing CCD template. "
            "Ensure the residue is not an unknown ligand (UNL) or otherwise lacking bonding information."
        )
    elif status == 7:
        message = f"Cannot neutralize amide nitrogen {b}: no removable hydrogen"
    else:
        message = (
            f"Unresolved link valence at {atoms.chain_id[i]}/{atoms.res_id[i]}/{rn[i]}/{an[i]} "
            f"(element={atoms.element[i]}, charge={c}, bond-order sum={float(b):g})"
        )
    return ValueError(message)


def validate_polymer_bond_batch(atoms: AtomArray, pairs: np.ndarray) -> None:
    """``validate_polymer_bond`` for many links at once (the first failing end, in link order, raises)."""
    ends = pairs.reshape(-1)  # (out, in) of the first link, then of the second, ...
    degree = bond_degree(atoms)
    element = atoms.element
    valence = np.array(
        [K.DEFAULT_VALENCE.get(str(x), 0) for x in element[ends]]
    ) + atoms.charge[ends].astype(np.int64)
    full = degree[ends] >= valence
    if not full.any():
        return
    b = atoms.bonds.as_array()
    hyd = np.isin(element, _HYD)
    n_h = np.zeros(len(atoms), np.int64)
    if len(b):
        np.add.at(n_h, b[hyd[b[:, 1]], 0], 1)
        np.add.at(n_h, b[hyd[b[:, 0]], 1], 1)
    cache: dict = {}
    for k in np.flatnonzero(full & (n_h[ends] == 0)).tolist():
        idx = int(ends[k])
        res_name = str(atoms.res_name[idx])
        groups = cache.setdefault(res_name, leaving_groups(res_name))
        if not groups.get(str(atoms.atom_name[idx])):
            message = f"Cannot infer polymer bond at {res_name}/{atoms.atom_name[idx]}: no free valence or declared leaving group"
            raise ValueError(message)
