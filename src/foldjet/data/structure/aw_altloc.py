"""Alternate-location selection for the native parse: which atoms of the altloc groups are kept.

Modes of the reference parser: ``first`` (alphabetically first letter per chain), ``random_per_chain``, a
specific letter, and ``random_clash_aware`` (one letter per residue; residues with altloc atoms within 5 A of each
other are merged into one group that takes one letter together; seeded Python ``random`` stream).

Notes on the clash-aware mode, from reading what the reference computes: it builds hard clash edges (altloc atoms of
different residues within 1.5 A that are not a bonded pair) and then drops every edge whose residue pair is also a
proximity pair (within 5 A).  A clash pair is always a proximity pair, so the clash list is always empty and the
solver is driven by the proximity groups alone.  Only that part is computed here; the random draws are made in the
same order so the stream stays identical.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

import numpy as np

from foldjet.data.structure import _aw_constants as K

DEFAULT_IDS = frozenset(K.ALTLOC_DEFAULT_IDS)
CLASH_DISTANCE = 1.5
PROXIMITY_DISTANCE = 5.0


def default_mask(altloc_ids: np.ndarray) -> np.ndarray:
    return np.isin(altloc_ids, tuple(DEFAULT_IDS))


def _groups(
    chain_id: np.ndarray,
    res_id: np.ndarray,
    altloc_ids: np.ndarray,
    non_default: np.ndarray,
) -> dict:
    groups: dict[tuple[str, int], dict[str, list[int]]] = {}
    for idx in np.flatnonzero(non_default).tolist():
        key = (str(chain_id[idx]), int(res_id[idx]))
        letters = groups.get(key)
        if letters is None:
            letters = groups[key] = defaultdict(list)
        letters[str(altloc_ids[idx])].append(idx)
    return {
        k: {lt: np.array(v, dtype=int) for lt, v in letters.items()}
        for k, letters in groups.items()
    }


def _proximity_pairs(
    groups: dict, coord: np.ndarray
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    from scipy.spatial import cKDTree

    idx, keys = [], []
    for key, letters in groups.items():
        for arr in letters.values():
            idx.extend(arr.tolist())
            keys.extend([key] * len(arr))
    if len(idx) < 2:
        return []
    idx_arr = np.array(idx, dtype=int)
    xyz = coord[idx_arr]
    valid = np.flatnonzero(~np.isnan(xyz).any(axis=1))
    if len(valid) < 2:
        return []
    tree = cKDTree(xyz[valid])
    pairs = tree.query_pairs(
        r=max(CLASH_DISTANCE, PROXIMITY_DISTANCE), output_type="ndarray"
    )
    if not len(pairs):
        return []
    d = np.linalg.norm(xyz[valid][pairs[:, 0]] - xyz[valid][pairs[:, 1]], axis=1)
    near = pairs[d <= PROXIMITY_DISTANCE]
    seen = set()
    for a, b in near.tolist():
        ka, kb = keys[valid[a]], keys[valid[b]]
        if ka != kb:
            seen.add((ka, kb) if ka < kb else (kb, ka))
    return list(seen)


def _solve(groups: dict, prefs: list, rng: random.Random) -> tuple[dict, set]:
    residues = list(groups)
    options = {r: list(groups[r]) for r in residues}
    for letters in options.values():
        rng.shuffle(letters)
    parent = {r: r for r in residues}

    def find(x: Any) -> Any:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in prefs:
        parent[find(a)] = find(b)
    members: dict = defaultdict(list)
    for r in residues:
        members[find(r)].append(r)
    glist = list(members.values())
    rng.shuffle(glist)
    assignment: dict = {}
    omitted: set = set()
    for group in glist:
        rng.shuffle(group)
        if len(group) == 1:
            res = group[0]
            assignment[res] = options[res][
                0
            ]  # no clash counts: the first minimum of equal scores
        else:
            letters = set()
            for res in group:
                letters.update(options[res])
            candidates = sorted(letters)
            rng.shuffle(candidates)
            best = min(
                candidates,
                key=lambda lt, g=group: -sum(1 for r in g if lt in options[r]),
            )
            for res in group:
                if best in options[res]:
                    assignment[res] = best
                else:
                    omitted.add(res)
    return assignment, omitted


def _struct_conn_pairs(block: Any) -> set:
    out: set = set()
    if block is None or "struct_conn" not in block:
        return out
    sc = "struct_conn"
    c1, a1, c2, a2 = (
        block.strings(sc, f"ptnr{p}_label_{f}")
        for p, f in ((1, "asym_id"), (1, "atom_id"), (2, "asym_id"), (2, "atom_id"))
    )
    s = []
    for p in (1, 2):
        seq = block.strings(sc, f"ptnr{p}_label_seq_id").copy()
        if block.has(sc, f"ptnr{p}_auth_seq_id"):
            seq[:] = np.where(
                seq == ".", block.strings(sc, f"ptnr{p}_auth_seq_id"), seq
            )
        s.append(seq)
    for x1, y1, z1, x2, y2, z2 in zip(c1, s[0], a1, c2, s[1], a2, strict=False):
        k1, k2 = (str(x1), str(y1), str(z1)), (str(x2), str(y2), str(z2))
        out.add((k1, k2))
        out.add((k2, k1))
    return out


def _parent_info(res_name: str) -> tuple[str | None, set[str] | None]:
    from foldjet.data.structure.aw_prep import _ccd, get_template

    index = _ccd()
    if res_name.upper() not in index:
        return None, None
    block = index.block(res_name.upper())
    if "chem_comp" not in block or not block.has(
        "chem_comp", "mon_nstd_parent_comp_id"
    ):
        return None, None
    value = block.text("chem_comp", "mon_nstd_parent_comp_id").strip().strip("'\"")
    if value in ("?", ".", ""):
        return None, None
    parent = value.upper()
    try:
        child_t, parent_t = (
            get_template(res_name, "remove"),
            get_template(parent, "remove"),
        )
    except Exception:  # noqa: BLE001
        return parent, None
    if child_t is None or parent_t is None:
        return parent, None
    pa, ca = set(parent_t.atom_name.tolist()), set(child_t.atom_name.tolist())
    return parent, (pa if pa < ca else None)


def _apply_parent_fallbacks(
    arr: dict, mask: np.ndarray, groups: dict, omitted: set, block: Any
) -> dict:
    from scipy.spatial import cKDTree

    from foldjet.data.structure.aw_funcs import get_polymerization_atoms

    if not omitted:
        return {}
    coord = arr["coord"]
    sel = np.flatnonzero(mask)
    valid = ~np.isnan(coord[sel]).any(axis=1)
    tree = cKDTree(coord[sel][valid]) if valid.any() else None
    sel_valid = sel[valid]
    sc_pairs = None
    out: dict = {}
    for res_key in sorted(omitted):
        if not (mask & (arr["chain_id"] == res_key[0])).any():
            continue
        first_letter = next(iter(groups[res_key]))
        indices = groups[res_key][first_letter]
        res_name = str(arr["res_name"][next(iter(groups[res_key].values()))[0]])
        parent, parent_atoms = _parent_info(res_name)
        if parent is None or parent_atoms is None:
            continue
        keep = np.array(
            [arr["atom_name"][i] in parent_atoms for i in indices], dtype=bool
        )
        fallback = indices[keep]
        if tree is not None and len(fallback):
            fc = coord[fallback]
            ok = ~np.isnan(fc).any(axis=1)
            for ci, c in zip(fallback[ok].tolist(), fc[ok], strict=False):
                for nb in tree.query_ball_point(c, r=CLASH_DISTANCE):
                    si = int(sel_valid[nb])
                    if sc_pairs is None:
                        sc_pairs = _struct_conn_pairs(block)
                    na, nb_ = str(arr["atom_name"][ci]), str(arr["atom_name"][si])
                    out_a, in_a = get_polymerization_atoms(str(arr["res_name"][ci]))
                    out_b, in_b = get_polymerization_atoms(str(arr["res_name"][si]))
                    bonded = (na == out_a and nb_ == in_b) or (
                        nb_ == out_b and na == in_a
                    )
                    if not bonded:
                        ka = (str(arr["chain_id"][ci]), str(arr["res_id"][ci]), na)
                        kb = (str(arr["chain_id"][si]), str(arr["res_id"][si]), nb_)
                        bonded = (ka, kb) in sc_pairs
                    if not bonded:
                        message = (
                            f"Parent fallback for chain {res_key[0]} res {res_key[1]} ({res_name} -> {parent}) clashes with "
                            f"chain {arr['chain_id'][si]} res {arr['res_id'][si]} atom {arr['atom_name'][si]}."
                        )
                        raise ValueError(message)
        mask[fallback] = True
        out[res_key] = parent
    return out


def select_altlocs(
    altloc_ids: np.ndarray,
    chain_id: np.ndarray,
    res_id: np.ndarray,
    res_name: np.ndarray,
    atom_name: np.ndarray,
    coord: np.ndarray,
    *,
    mode: str,
    seed: int | None,
    block: Any = None,
) -> tuple[np.ndarray, dict]:
    """``(keep mask, {(chain, res_id): parent code})`` of an altloc choice; the parent codes rename fallback residues."""
    defaults = default_mask(altloc_ids)
    if mode == "random_clash_aware":
        groups = _groups(chain_id, res_id, altloc_ids, ~defaults)
        if not groups:
            return np.ones(len(altloc_ids), bool), {}
        prefs = _proximity_pairs(groups, coord)
        assignment, omitted = _solve(groups, prefs, random.Random(seed))
        mask = defaults.copy()
        for key, letter in assignment.items():
            mask[groups[key][letter]] = True
        arr = {
            "coord": coord,
            "chain_id": chain_id,
            "res_id": res_id,
            "res_name": res_name,
            "atom_name": atom_name,
        }
        return mask, _apply_parent_fallbacks(arr, mask, groups, omitted, block)
    if mode in ("first", "random_per_chain"):
        mask = defaults.copy()
        rng = random.Random(seed) if mode == "random_per_chain" else None
        for chain in np.unique(chain_id):
            cm = chain_id == chain
            letters = [a for a in np.unique(altloc_ids[cm]) if str(a).isalpha()]
            if letters:
                chosen = rng.choice(letters) if rng else letters[0]
                mask |= cm & (altloc_ids == chosen)
        return mask, {}
    if mode not in altloc_ids:
        raise ValueError(
            f"Altloc '{mode}' not found. Available: {[a for a in np.unique(altloc_ids) if str(a).isalpha()]}"
        )
    return defaults | (altloc_ids == mode), {}
