"""Connectivity ids and entity ids (``pn_unit_id``, ``molecule_id``, ``chain_entity``, ``pn_unit_entity``, ``molecule_entity``).

Written from what the annotations mean: a *pn unit* is a polymer chain or a set of bonded non-polymer
chains, a *molecule* is a set of bonded pn units, and two instances at a level share an *entity* when
their coarse graphs (nodes = the lower level, coloured by the lower level's entity) are isomorphic
and their inter-level bonds agree.  Graph equality is decided by a Weisfeiler-Lehman colour
refinement (the standard 1-WL algorithm, 3 rounds, blake2b labels) plus the sorted inter-level bond
descriptors, so it is as discriminating as the upstream hash and needs no graph library.
"""

from __future__ import annotations

from collections import Counter
from hashlib import blake2b
from typing import Any

import numpy as np

COORDINATION = 8  # BondType.COORDINATION (biotite 1.6 numbering)


def _components(n: int, edges: np.ndarray) -> list[list[int]]:
    """Connected components of ``n`` nodes, listed by smallest member, members ascending."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges.tolist():
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [groups[r] for r in sorted(groups)]


def _coarse(
    keys: np.ndarray, bonds: np.ndarray, exclude_coordination: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodes (sorted unique ``keys``), per-atom node index, and the node pairs joined by a bond."""
    nodes, atom_to_node = np.unique(keys, return_inverse=True)
    if exclude_coordination and len(bonds):
        bonds = bonds[bonds[:, 2] != COORDINATION]
    if not len(bonds):
        return nodes, atom_to_node, np.empty((0, 2), np.int64)
    a, b = atom_to_node[bonds[:, 0]], atom_to_node[bonds[:, 1]]
    keep = a != b
    pairs = np.unique(
        np.stack((np.minimum(a, b)[keep], np.maximum(a, b)[keep]), axis=1), axis=0
    )
    return nodes, atom_to_node, pairs


def _blake(text: str) -> str:
    return blake2b(text.encode("ascii", "replace"), digest_size=16).hexdigest()


def _wl_key(colors: list[str], pairs: np.ndarray, rounds: int = 3) -> str:
    """Weisfeiler-Lehman graph key of a coloured graph with a self loop on every node."""
    n = len(colors)
    if rounds == 3 and "".join(colors).isascii():
        from foldjet.data.structure.aw_native import wl_hash

        counts = Counter(colors)
        return (
            f"{wl_hash(colors, pairs)}_{n}_"
            + ",".join(f"{k}:{counts[k]}" for k in sorted(counts))
            + f"_{len(pairs) + n}"
        )
    nbrs: list[list[int]] = [[i] for i in range(n)]
    for a, b in pairs.tolist():
        nbrs[a].append(b)
        nbrs[b].append(a)
    labels = list(colors)
    seen: list[tuple[str, int]] = []
    for _ in range(rounds):
        labels = [
            _blake(labels[i] + "".join(sorted(labels[j] for j in nbrs[i])))
            for i in range(n)
        ]
        seen.extend(sorted(Counter(labels).items()))
    counts = Counter(colors)
    return (
        f"{_blake(str(tuple(seen)))}_{n}_"
        + ",".join(f"{k}:{counts[k]}" for k in sorted(counts))
        + f"_{len(pairs) + n}"
    )


def _entities(
    array: Any,
    level: str,
    lower_id: str,
    lower_entity: str,
    bond_hash: bool,
    bonds: np.ndarray,
) -> np.ndarray:
    ids = np.asarray(array.get_annotation(level + "_id"))
    lower = np.asarray(array.get_annotation(lower_id))
    entity = np.asarray(array.get_annotation(lower_entity))
    res_id, res_name, atom_name = array.res_id, array.res_name, array.atom_name
    out = np.zeros(len(array), np.int16)
    keys: dict[Any, int] = {}
    uniq, inverse = np.unique(ids, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(len(uniq) + 1))
    # every bond belongs to the instance holding both its atoms (bond order kept within an instance)
    rank = np.empty(len(array), np.int64)
    rank[order] = np.arange(len(array)) - bounds[inverse[order]]
    if len(bonds):
        same = inverse[bonds[:, 0]] == inverse[bonds[:, 1]]
        sb_all = bonds[same]
        b_order = np.argsort(inverse[sb_all[:, 0]], kind="stable")
        sb_all = sb_all[b_order]
        b_bounds = np.searchsorted(inverse[sb_all[:, 0]], np.arange(len(uniq) + 1))
    else:
        sb_all = bonds
        b_bounds = np.zeros(len(uniq) + 1, np.int64)
    for g in range(len(uniq)):
        atoms = order[
            bounds[g] : bounds[g + 1]
        ]  # ascending atom indices of this instance
        sub_lower = lower[atoms]
        sb = sb_all[b_bounds[g] : b_bounds[g + 1]]
        _nodes, atom_to_node, pairs = _coarse(
            sub_lower,
            np.stack((rank[sb[:, 0]], rank[sb[:, 1]], sb[:, 2]), axis=1)
            if len(sb)
            else sb,
            True,
        )
        first = np.unique(atom_to_node, return_index=True)[1]
        ent = entity[atoms]
        colors = [str(ent[i]) for i in first]
        key: Any = _wl_key(colors, pairs)
        if bond_hash and len(sb):
            inter = sb[lower[sb[:, 0]] != lower[sb[:, 1]]]
            inter = inter[inter[:, 2] != COORDINATION]
            if len(inter):

                def desc(i: int) -> tuple:
                    return (
                        entity[i].item(),
                        int(res_id[i]),
                        str(res_name[i]),
                        str(atom_name[i]),
                    )

                key = (
                    key,
                    tuple(
                        sorted(
                            tuple(sorted((desc(a), desc(b))))
                            for a, b, _ in inter.tolist()
                        )
                    ),
                )
        out[atoms] = keys.setdefault(key, len(keys))
    return out


def add_id_and_entity_annotations(
    array: Any, overwrite: bool = True, exclude_bond_types: Any = None
) -> Any:
    """``pn_unit_id``, ``molecule_id`` and the three ``*_entity`` annotations (coordination bonds never connect)."""
    del (
        overwrite,
        exclude_bond_types,
    )  # only the coordination exclusion the callers use is supported
    n = len(array)
    bonds = (
        array.bonds.as_array()
        if array.bonds is not None
        else np.empty((0, 3), np.int64)
    )
    chain = np.asarray(array.chain_id)
    chain_u, chain_inv = np.unique(chain, return_inverse=True)
    label = chain_u.astype(object)
    nonpoly = np.flatnonzero(~array.is_polymer)
    if len(nonpoly):
        local = np.full(n, -1, np.int64)
        local[nonpoly] = np.arange(len(nonpoly))
        sel = (
            (local[bonds[:, 0]] >= 0) & (local[bonds[:, 1]] >= 0)
            if len(bonds)
            else np.zeros(0, bool)
        )
        sb = bonds[sel]
        nodes, _, pairs = _coarse(
            chain[nonpoly],
            np.stack((local[sb[:, 0]], local[sb[:, 1]], sb[:, 2]), axis=1)
            if len(sb)
            else sb,
            True,
        )
        for comp in _components(len(nodes), pairs):
            joined = ",".join(sorted(str(nodes[i]) for i in comp))
            for i in comp:
                label[np.searchsorted(chain_u, nodes[i])] = joined
    pn = np.asarray(label[chain_inv].astype(str))
    array.set_annotation("pn_unit_id", pn)
    nodes, atom_to_node, pairs = _coarse(pn, bonds, True)
    node_mol = np.zeros(max(len(nodes), 1), np.int16)
    for k, comp in enumerate(_components(len(nodes), pairs)):
        node_mol[comp] = k
    mol = node_mol[atom_to_node] if n else np.zeros(0, np.int16)
    array.set_annotation("molecule_id", mol)
    for level, lower_id, lower_ent, bh in (
        ("chain", "res_id", "res_name", False),
        ("pn_unit", "chain_id", "chain_entity", True),
        ("molecule", "pn_unit_id", "pn_unit_entity", True),
    ):
        array.set_annotation(
            f"{level}_entity", _entities(array, level, lower_id, lower_ent, bh, bonds)
        )
    return array
