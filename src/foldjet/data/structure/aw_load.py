"""Reading ``atom_site`` into atom arrays: models, label ids, extra fields, altloc choice, cell box."""

from __future__ import annotations

from typing import Any

import numpy as np

from foldjet.data.structure.atomarray import AtomArray
from foldjet.data.structure.aw_altloc import select_altlocs


def validate_label_seq_ids(block: Any) -> None:
    """Reject inconsistent entity / polymer sequence identity in ``atom_site`` (same checks as the reference)."""
    c = "atom_site"
    if not (block.has(c, "label_asym_id") and block.has(c, "label_seq_id")):
        return
    asym = block.strings(c, "label_asym_id")
    seq = block.strings(c, "label_seq_id")
    missing = np.isin(seq, (".", "?"))
    ent = (
        block.strings(c, "label_entity_id") if block.has(c, "label_entity_id") else None
    )
    uniq, inv = np.unique(asym, return_inverse=True)
    n_missing = np.bincount(inv, weights=missing, minlength=len(uniq))
    count = np.bincount(inv, minlength=len(uniq))
    mixed = (n_missing > 0) & (n_missing < count)
    if mixed.any():
        message = (
            f"CIF label_asym_id '{uniq[np.flatnonzero(mixed)[0]]}' mixes defined and missing label_seq_id values. "
            "Polymer members, including noncanonical monomers, require label_seq_id; standalone "
            "non-polymers must use a separate label_asym_id."
        )
        raise ValueError(message)
    if ent is not None:
        _, ent_inv = np.unique(ent, return_inverse=True)
        width = int(ent_inv.max()) + 1
        key = np.unique(inv.astype(np.int64) * width + ent_inv)
        per_chain = np.bincount(key // width, minlength=len(uniq))
        if (per_chain > 1).any():
            message = f"CIF label_asym_id '{uniq[np.flatnonzero(per_chain > 1)[0]]}' maps to multiple label_entity_id values."
            raise ValueError(message)
    if (
        ent is None
        or "entity" not in block
        or not (block.has("entity", "id") and block.has("entity", "type"))
    ):
        return
    types = dict(
        zip(block.strings("entity", "id"), block.strings("entity", "type"), strict=True)
    )
    poly = np.array(
        [types.get(e, "").strip().lower() == "polymer" for e in ent.tolist()], bool
    )
    bad = missing & poly
    if bad.any():
        message = (
            f"CIF polymer label_asym_id '{asym[np.flatnonzero(bad)[0]]}' has missing label_seq_id values. Every polymer member, "
            "including noncanonical monomers, must have a sequence ID."
        )
        raise ValueError(message)


def _continuous_res_ids(
    chain: np.ndarray, auth: np.ndarray, ins: np.ndarray
) -> np.ndarray:
    """Residue numbers counted from the residue starts of (chain, auth_seq_id, insertion code), restarting per chain."""
    n = len(chain)
    if n == 0:
        return np.zeros(0, np.int64)
    start = np.ones(n, bool)
    start[1:] = (
        (chain[1:] != chain[:-1]) | (auth[1:] != auth[:-1]) | (ins[1:] != ins[:-1])
    )
    ids = np.cumsum(start)
    cstart = np.ones(n, bool)
    cstart[1:] = (chain[1:] != chain[:-1]) | (np.diff(auth) < 0)
    first = np.flatnonzero(cstart)
    seg = np.cumsum(cstart) - 1
    return (ids - ids[first][seg] + 1).astype(np.int64)


def _box_vectors(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    al, be, ga = np.deg2rad([alpha, beta, gamma])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    vol = (
        a
        * b
        * c
        * np.sqrt(
            1
            - np.cos(al) ** 2
            - np.cos(be) ** 2
            - np.cos(ga) ** 2
            + 2 * np.cos(al) * np.cos(be) * np.cos(ga)
        )
    )
    return np.array(
        [
            [a, 0, 0],
            [b * np.cos(ga), b * np.sin(ga), 0],
            [cx, cy, vol / (a * b * np.sin(ga))],
        ],
        dtype=np.float32,
    )


def _cell_box(block: Any) -> np.ndarray | None:
    if "cell" in block and all(block.has("cell", f"length_{x}") for x in "abc"):
        la, lb, lc = (float(block.floats("cell", f"length_{x}")[0]) for x in "abc")
        angles = [
            float(block.floats("cell", f"angle_{x}")[0])
            for x in ("alpha", "beta", "gamma")
        ]
        if not (np.isnan([la, lb, lc, *angles]).any()):
            return _box_vectors(la, lb, lc, *angles)
    return None


def _model_blocks(models: np.ndarray) -> tuple[list[int], list[slice]]:
    ids = list(dict.fromkeys(models.tolist()))
    _, first = np.unique(models, return_index=True)
    starts = [*np.sort(first).tolist(), len(models)]
    return ids, [slice(starts[i], starts[i + 1]) for i in range(len(ids))]


def _annotations(block: Any, sl: slice) -> AtomArray:
    c = "atom_site"
    n = sl.stop - sl.start
    a = AtomArray(n)
    a.coord = np.stack(
        [block.floats(c, f"Cartn_{x}")[sl] for x in "xyz"], axis=1
    ).astype(np.float32)
    chain = block.strings(c, "label_asym_id")[sl]
    seq = block.ints(c, "label_seq_id", null=-1)[sl].astype(np.int64)
    ins = (
        block.strings(c, "pdbx_PDB_ins_code", null_to="")[sl]
        if block.has(c, "pdbx_PDB_ins_code")
        else np.full(n, "", "U1")
    )
    ins = np.where(np.isin(ins, ("?", ".")), "", ins)
    if block.has(c, "auth_seq_id"):
        auth = block.ints(c, "auth_seq_id", null=-1)[sl].astype(np.int64)
        seq = np.where(seq == -1, _continuous_res_ids(chain, auth, ins), seq)
    a.set_annotation("chain_id", chain)
    a.set_annotation("res_id", seq)
    a.set_annotation("res_name", block.strings(c, "label_comp_id")[sl])
    a.set_annotation("hetero", (block.strings(c, "group_PDB") == "HETATM")[sl])
    a.set_annotation("atom_name", block.strings(c, "label_atom_id")[sl])
    a.set_annotation("element", block.strings(c, "type_symbol")[sl])
    a.set_annotation("ins_code", np.full(n, "", "U1"))
    a.set_annotation(
        "label_alt_id",
        block.strings(c, "label_alt_id")[sl]
        if block.has(c, "label_alt_id")
        else np.full(n, ".", "U1"),
    )
    if block.has(
        c, "id"
    ):  # kept only when no atom is inserted later (the insertion keeps the annotations every part has)
        a.set_annotation("atom_id", block.ints(c, "id", null=-1)[sl].astype(np.int64))
    if block.has(c, "label_alt_id"):
        a.set_annotation("altloc_id", block.strings(c, "label_alt_id")[sl])
    if block.has(c, "label_entity_id"):
        a.set_annotation(
            "label_entity_id",
            block.ints(c, "label_entity_id", null=-1)[sl].astype(np.int16),
        )
    if block.has(c, "auth_seq_id"):
        a.set_annotation(
            "auth_seq_id", block.ints(c, "auth_seq_id", null=-1)[sl].astype(np.int64)
        )
    a.set_annotation(
        "b_factor",
        block.floats(c, "B_iso_or_equiv")[sl]
        if block.has(c, "B_iso_or_equiv")
        else np.zeros(n),
    )
    if block.has(c, "occupancy"):
        a.set_annotation("occupancy", block.floats(c, "occupancy")[sl])
    ch = (
        np.nan_to_num(block.floats(c, "pdbx_formal_charge"), nan=0.0)[sl]
        if block.has(c, "pdbx_formal_charge")
        else np.zeros(n)
    )
    a.set_annotation("charge", ch.astype(np.int8))
    if block.has(c, "transformation_id"):
        a.set_annotation("transformation_id", block.strings(c, "transformation_id")[sl])
    a.box = _cell_box(block)
    return a


def _choose_altlocs(
    a: AtomArray,
    extra_coords: np.ndarray | None,
    block: Any,
    mode: str,
    seed: int | None,
) -> tuple[AtomArray, np.ndarray | None]:
    if not block.has("atom_site", "label_alt_id"):
        return a, extra_coords
    alt = a.label_alt_id
    if not np.any(~np.isin(alt, ("", ".", "?", " "))):
        return a, extra_coords
    mask, parent = select_altlocs(
        alt,
        a.chain_id,
        a.res_id,
        a.res_name,
        a.atom_name,
        a.coord,
        mode=mode,
        seed=seed,
        block=block,
    )
    a = a[mask]
    if extra_coords is not None:
        extra_coords = extra_coords[:, mask]
    for (chain, rid), code in parent.items():
        fb = (a.chain_id == chain) & (a.res_id == rid)
        a.res_name[fb] = code
    return a, extra_coords


def load_models(
    block: Any, *, model: int | None, altloc: str, altloc_seed: int | None
) -> tuple[str, Any, list[int]]:
    """``("stack", (atoms, coords[M, N, 3]), ids)`` for the models of one file, or ``("list", [atoms...], ids)`` when
    the models differ in size (each model then loaded alone with the ``first`` altloc rule).
    """
    c = "atom_site"
    if c not in block:
        message = "no atom_site category"
        raise ValueError(message)
    validate_label_seq_ids(block)
    n = block.nrows(c)
    models = (
        block.ints(c, "pdbx_PDB_model_num", null=1)
        if block.has(c, "pdbx_PDB_model_num")
        else np.ones(n, np.int32)
    )
    ids, slices = _model_blocks(models)
    count = len(ids)
    if model is None:
        first = slices[0]
        length = first.stop - first.start
        if length * count != n:  # unequal model sizes: every model on its own
            arrays = []
            for sl in slices:
                a = _annotations(block, sl)
                arrays.append(_choose_altlocs(a, None, block, "first", None)[0])
            return "list", arrays, ids
        a = _annotations(block, first)
        coords = (
            np.stack([block.floats(c, f"Cartn_{x}") for x in "xyz"], axis=1)
            .astype(np.float32)
            .reshape(count, length, 3)
        )
        a, coords = _choose_altlocs(a, coords, block, altloc, altloc_seed)
        return "stack", (a, coords), ids
    if model == 0:
        message = "The model index must not be 0"
        raise ValueError(message)
    model = count + model + 1 if model < 0 else model
    if model > count:
        message = f"The file has {count} models, the given model {model} does not exist"
        raise ValueError(message)
    a = _choose_altlocs(
        _annotations(block, slices[model - 1]), None, block, altloc, altloc_seed
    )[0]
    return "stack", (a, a.coord[None].copy()), [ids[model - 1]]
