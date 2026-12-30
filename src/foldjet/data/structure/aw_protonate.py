"""Hydrogens for chains of standard amino acids at pH 7.4 (native; what ``atomworks.experimental.protonation.add_hydrogens`` gives them).

Scope: every residue is one of the 20 standard amino acids with its full heavy-atom set and no hydrogens; anything else raises
``NotImplementedError`` (ligands, nucleic acids, metals, missing atoms, D-residues are not handled here).

Two data files carry the chemistry: ``aw_protonation_states.json`` (per residue type: the formal charges and the hydrogens
(name, parent) the library assigns at pH 7.4, captured from its output on real arrays; an N-terminal residue loses its backbone H
for H1/H2/H3 and its N takes +1, as the library's terminus patch does) and ``aw_hydrogen_icoors.json`` (internal coordinates of
the hydrogens, derived from TMol, Apache-2.0: https://github.com/uw-ipd/tmol). Positions are built from the heavy atoms with the
same frame construction as the library, so they agree to floating-point rounding.
"""

from __future__ import annotations

import functools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from foldjet.data.structure.atomarray import AtomArray, BondList
from foldjet.data.structure.plus import AtomArrayPlus

_HERE = Path(__file__).parent
_HEAVY, _ROW, _DOWN = 0, 1, 2


@functools.cache
def _states() -> dict[str, dict]:
    return json.loads((_HERE / "aw_protonation_states.json").read_text())


@functools.cache
def _entries() -> dict[str, tuple]:
    """Table entries per residue code: ``(entry, hydrogen names, rows)`` with rows ``(name, parent, gp, ggp, d, theta, phi)``."""
    table = json.loads((_HERE / "aw_hydrogen_icoors.json").read_text())
    raw = {k: v for k, v in table.items() if not k.startswith("_")}
    for terminus in table["_termini"]:
        for entry, body in [
            (k, v) for k, v in raw.items() if v["code"] in terminus["codes"]
        ]:
            patch = {k: terminus[k] for k in ("without", "hydrogens") if k in terminus}
            raw[entry + terminus["suffix"]] = {
                "code": body["code"],
                "extends": entry,
                **patch,
            }

    def rows_for(entry: str) -> list[list]:
        body = raw[entry]
        inherited = rows_for(body["extends"]) if "extends" in body else []
        dropped = set(body.get("without", ()))
        return [row for row in inherited if row[0] not in dropped] + (
            body.get("hydrogens") or []
        )

    grouped: dict[str, list] = defaultdict(list)
    for entry, body in raw.items():
        rows = tuple(
            (name, parent, gp, ggp, d, math.radians(theta), math.radians(phi))
            for name, parent, gp, ggp, phi, theta, d in rows_for(entry)
        )
        grouped[body["code"]].append((entry, frozenset(r[0] for r in rows), rows))
    return {code: tuple(v) for code, v in grouped.items()}


@functools.lru_cache(maxsize=1024)
def _select_entry(code: str, names: frozenset[str]) -> tuple | None:
    """The table entry whose hydrogens include all of ``names`` the table knows; the one with fewest rows wins."""
    entries = _entries().get(code, ())
    wanted = names & frozenset().union(*(n for _, n, _ in entries))
    candidates = [
        (entry, rows) for entry, hn, rows in entries if wanted and wanted <= hn
    ]
    return (
        min(candidates, key=lambda c: (len(c[1]), "_D" in c[0], c[0]))[1]
        if candidates
        else None
    )


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 1e-8, v / norm, np.nan)


def _perpendicular(v: np.ndarray) -> np.ndarray:
    axis = np.zeros(v.shape)
    axis[np.arange(len(v)), np.argmin(np.abs(np.nan_to_num(v, nan=1.0)), axis=-1)] = 1.0
    return _unit(np.cross(v, axis))


def build_coordinates(
    parent: np.ndarray, grandparent: np.ndarray, great: np.ndarray, geometry: np.ndarray
) -> np.ndarray:
    """Positions at (distance, theta, phi) from ``parent`` in the frame of ``parent``, ``grandparent`` and ``great`` (Rosetta convention)."""
    parent, grandparent, great = np.broadcast_arrays(parent, grandparent, great)
    x_axis = _unit(parent - grandparent)
    second = great - grandparent
    norm = np.linalg.norm(second, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        y_axis = np.where(norm > 1e-8, second / norm, 0.0)
    z_axis = np.cross(x_axis, y_axis)
    collinear = np.linalg.norm(z_axis, axis=-1) < 1e-8
    if collinear.any():
        z_axis[collinear] = _perpendicular(x_axis[collinear])
    z_axis = _unit(z_axis)
    y_axis = np.cross(z_axis, x_axis)
    d, theta, phi = np.moveaxis(np.asarray(geometry, dtype=np.float64), -1, 0)
    offset = np.stack(
        [
            d * np.cos(theta),
            d * np.sin(theta) * np.cos(phi),
            d * np.sin(theta) * np.sin(phi),
        ],
        -1,
    )
    return (
        parent
        + x_axis * offset[..., :1]
        + y_axis * offset[..., 1:2]
        + z_axis * offset[..., 2:]
    )


def _state(code: str, nterm: bool) -> dict:
    state = _states().get(f"{code}|I")
    if state is None:
        message = f"protonation: {code!r} is not a standard amino acid"
        raise NotImplementedError(message)
    if not nterm:
        return state
    if code == "PRO":
        message = "protonation: an N-terminal proline is placed by the library's rule path, which is not ported"
        raise NotImplementedError(message)
    hydrogens = []
    for name, parent in state["H"]:
        if (name, parent) == ("H", "N"):
            hydrogens += [["H1", "N"], ["H2", "N"], ["H3", "N"]]
        else:
            hydrogens.append([name, parent])
    return {
        "heavy": state["heavy"],
        "charge": {**state["charge"], "N": 1},
        "H": hydrogens,
    }


def add_hydrogens(array: AtomArray) -> AtomArrayPlus:
    """The array with hydrogens (and the library's pH 7.4 formal charges), as a minimal :class:`AtomArrayPlus`.

    Only the annotations the interaction annotator reads are carried: chain and residue identifiers, atom and residue names,
    element, charge.
    """
    n = len(array)
    if array.bonds is None:
        message = (
            "Input atom_array has no bonds. Bonds must be assigned before protonation."
        )
        raise ValueError(message)
    categories = array.get_annotation_categories()
    element = np.char.upper(array.element.astype(str))
    if np.isin(element, ["H", "D"]).any():
        message = "protonation: input hydrogens are not handled natively"
        raise NotImplementedError(message)
    coord = np.asarray(array.coord, dtype=np.float64)
    if not np.isfinite(coord).all():
        message = "protonation: non-finite coordinates are not handled natively"
        raise NotImplementedError(message)
    chain = array.chain_iid if "chain_iid" in categories else array.chain_id
    starts = array.get_residue_starts(add_exclusive_stop=True)
    names_all = array.atom_name
    bonds = array.bonds.as_array()
    # per residue: state, hydrogen rows
    h_parent_atom: list[int] = []
    h_name: list[str] = []
    h_res: list[int] = []
    charge = np.zeros(
        n,
        dtype=array.get_annotation("charge").dtype
        if "charge" in categories
        else np.int8,
    )
    row_geometry: list[tuple] = []
    row_gp: list[
        tuple[int, int]
    ] = []  # (kind, index) -> atom index (heavy) or row number
    row_ggp: list[tuple[int, int]] = []
    link_prev: dict[int, int] = {}
    atom_res = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    c_of = {}
    for r in range(len(starts) - 1):
        s, e = starts[r], starts[r + 1]
        local = {str(nm): s + i for i, nm in enumerate(names_all[s:e])}
        if "C" in local:
            c_of[r] = local["C"]
    n_of = {}
    for r in range(len(starts) - 1):
        s, e = starts[r], starts[r + 1]
        for i, nm in enumerate(names_all[s:e]):
            if nm == "N":
                n_of[r] = s + i
    for a, b, _ in bonds.tolist():
        for x, y in ((a, b), (b, a)):
            rx, ry = atom_res[x], atom_res[y]
            if (
                rx != ry
                and n_of.get(rx) == x
                and c_of.get(ry) == y
                and chain[x] == chain[y]
            ):
                link_prev[rx] = y
    total_rows = 0
    for r in range(len(starts) - 1):
        s, e = starts[r], starts[r + 1]
        code = str(array.res_name[s])
        nterm = r == 0 or chain[s] != chain[starts[r - 1]]
        state = _state(code, nterm)
        local_names = [str(x) for x in names_all[s:e]]
        if local_names != state["heavy"]:
            message = f"protonation: residue {code} {array.res_id[s]} does not have the full standard heavy-atom set"
            raise NotImplementedError(message)
        for nm, q in state["charge"].items():
            charge[s + local_names.index(nm)] = q
        hnames = [h for h, _ in state["H"]]
        rows = _select_entry(code, frozenset(hnames))
        if rows is None:
            message = (
                f"protonation: no internal-coordinate entry for {code} with {hnames}"
            )
            raise NotImplementedError(message)
        by_name = {row[0]: row for row in rows}
        heavy_pos = {nm: s + i for i, nm in enumerate(local_names)}
        row_pos = {h: total_rows + i for i, h in enumerate(hnames)}
        for h, parent in state["H"]:
            row = by_name.get(h)
            if row is None or row[1] != parent:
                message = (
                    f"protonation: {code} hydrogen {h} has no table row on {parent}"
                )
                raise NotImplementedError(message)
            refs = []
            for ref in row[2:4]:
                if ref in heavy_pos:
                    refs.append((_HEAVY, heavy_pos[ref]))
                elif ref in row_pos:
                    refs.append((_ROW, row_pos[ref]))
                elif ref == "down" and r in link_prev:
                    refs.append((_DOWN, link_prev[r]))
                else:
                    message = f"protonation: {code} hydrogen {h} needs the rule-based placement (reference {ref!r} unavailable)"
                    raise NotImplementedError(message)
            h_parent_atom.append(heavy_pos[parent])
            h_name.append(h)
            h_res.append(r)
            row_gp.append(refs[0])
            row_ggp.append(refs[1])
            row_geometry.append(row[4:7])
        total_rows += len(hnames)
    n_h = total_rows
    # placement by levels: a row whose reference is another row is built after it
    known = np.full((n + n_h, 3), np.nan)
    known[:n] = coord
    level = np.zeros(n_h, dtype=np.int64)
    all_deps = [
        [ix for kind, ix in (row_gp[i], row_ggp[i]) if kind == _ROW] for i in range(n_h)
    ]
    for _ in range(n_h + 1):
        new_level = np.array(
            [1 + max((level[d] for d in deps), default=0) for deps in all_deps],
            dtype=np.int64,
        )
        if np.array_equal(new_level, level):
            break
        level = new_level
    else:
        message = "protonation: circular hydrogen references"
        raise NotImplementedError(message)
    geometry = np.array(row_geometry, dtype=np.float64).reshape(-1, 3)
    parent_idx = np.array(h_parent_atom, dtype=np.int64)

    def ref_index(refs: list[tuple[int, int]]) -> np.ndarray:
        return np.array(
            [ix if kind != _ROW else n + ix for kind, ix in refs], dtype=np.int64
        )

    gp_idx, ggp_idx = ref_index(row_gp), ref_index(row_ggp)
    for depth in range(1, int(level.max(initial=0)) + 1):
        rows = np.flatnonzero(level == depth)
        known[n + rows] = build_coordinates(
            known[parent_idx[rows]],
            known[gp_idx[rows]],
            known[ggp_idx[rows]],
            geometry[rows],
        )
    h_coord = known[n:]
    # assemble in the library's order: per residue, heavy atoms then hydrogens
    h_res_arr = np.array(h_res, dtype=np.int64)
    order_keys = np.concatenate([atom_res, h_res_arr])
    is_h_flag = np.concatenate(
        [np.zeros(n, dtype=np.int8), np.ones(n_h, dtype=np.int8)]
    )
    within = np.concatenate([np.arange(n), np.arange(n_h)])
    order = np.lexsort((within, is_h_flag, order_keys))
    new_index = np.empty(n + n_h, dtype=np.int64)
    new_index[order] = np.arange(n + n_h)
    out = AtomArrayPlus(n + n_h)
    out.coord = np.concatenate([coord, h_coord])[order].astype(np.float32)
    src = np.concatenate(
        [np.arange(n), parent_idx]
    )  # the atom each output atom takes residue-level fields from
    for field in ("chain_id", "chain_iid", "res_id", "res_name", "ins_code", "hetero"):
        if field in categories:
            out.set_annotation(field, array.get_annotation(field)[src][order])
    out.set_annotation(
        "atom_name",
        np.concatenate(
            [
                names_all.astype(
                    f"<U{max(6, max((len(x) for x in h_name), default=0))}"
                ),
                np.array(h_name, dtype="<U6"),
            ]
        )[order],
    )
    out.set_annotation(
        "element",
        np.concatenate([array.element.astype("<U2"), np.full(n_h, "H", dtype="<U2")])[
            order
        ],
    )
    out.set_annotation(
        "charge", np.concatenate([charge, np.zeros(n_h, dtype=charge.dtype)])[order]
    )
    heavy_bonds = bonds.copy()
    heavy_bonds[:, :2] = new_index[heavy_bonds[:, :2]]
    h_bonds = np.stack(
        [
            new_index[parent_idx],
            new_index[n + np.arange(n_h)],
            np.ones(n_h, dtype=np.int64),
        ],
        axis=1,
    )
    out.bonds = BondList(n + n_h, np.vstack([heavy_bonds, h_bonds]))
    return out
