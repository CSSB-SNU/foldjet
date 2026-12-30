"""``insert_expandable_segment``: put one sentinel atom (an expandable segment of ``seg_min``..``seg_max`` residues) into an array.

Written from the behaviour RFD4 relies on: the sentinel copies one atom's annotations, takes the identity
of a segment (res_name ``"<min>-<max>"``, atom ``UNK``, NaN coordinates, hetero), joins the chain (or starts a
new one), gets the flanking polymer bonds, and the id / entity / index annotations that existed are re-derived.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from foldjet.data.structure import _aw_constants as K
from foldjet.data.structure.atomarray import BondType
from foldjet.data.structure.aw_annotator import ANNOTATOR_REGISTRY, ensure_annotations
from foldjet.data.structure.aw_funcs import (
    add_global_atom_id_annotation,
    add_global_token_id_annotation,
    add_iid_annotations,
    insert_atoms,
)
from foldjet.data.structure.aw_ids import add_id_and_entity_annotations
from foldjet.data.structure.aw_providers import ChainType, ChainTypeInfo
from foldjet.data.structure.plus import (
    C_CTR,
    C_NTR,
    S_SEGMAX,
    S_SEGMIN,
    STANDARD_ANNOTATIONS,
    as_atom_array_plus,
)

SEG_UID = "_expseg_uid"  # tells otherwise identical sentinels apart
_REDERIVED = {
    "atom_id",
    "token_id",
    "within_chain_res_idx",
    "within_chain_source_res_idx",
    "within_poly_res_idx",
    "chain_entity",
    "chain_iid",
    *K.MOLECULE_LEVEL_ANNOTATIONS,
    *K.PN_UNIT_LEVEL_ANNOTATIONS,
}


def _widen_res_name(array: Any, width: int) -> None:
    if array.res_name.dtype.itemsize // 4 < width:
        array.set_annotation("res_name", array.res_name.astype(f"<U{width}"))


def _within_group_res_idx(array: Any, group_by: str) -> np.ndarray:
    starts = array.get_residue_starts()
    groups = np.asarray(array.get_annotation(group_by))[starts]
    idx = np.empty(len(starts), np.int32)
    for g in np.unique(groups):
        m = groups == g
        idx[m] = np.arange(m.sum())
    return np.repeat(idx, np.diff(np.append(starts, len(array))))


def _within_group_source_res_idx(array: Any, group_by: str) -> np.ndarray:
    groups = np.asarray(array.get_annotation(group_by))
    out = array.res_id.copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] -= out[m].min()
    return out


def _within_poly_res_idx(array: Any) -> np.ndarray:
    if "within_chain_res_idx" in array.get_annotation_categories():
        out = array.within_chain_res_idx.copy()
    else:
        out = _within_group_res_idx(array, "chain_iid")
    out[~array.is_polymer] = -1
    return out


def _make_sentinel(
    array: Any,
    src: int,
    seg_min: int,
    seg_max: int,
    chain_id: str,
    res_id: int,
    uid: int,
    chain_type: Any,
) -> tuple[Any, set[str]]:
    sentinel = as_atom_array_plus(array[src : src + 1].copy())
    have = set(array.get_annotation_categories())
    sentinel.chain_id[:] = chain_id
    name = f"{seg_min}-{seg_max}"
    _widen_res_name(sentinel, max(9, len(name)))
    sentinel.res_name[:] = name
    sentinel.atom_name[:] = K.UNKNOWN_ATOM_NAME
    sentinel.element[:] = K.UNKNOWN_ELEMENT
    sentinel.coord[:] = K.UNKNOWN_COORD_VALUE
    sentinel.hetero[:] = True
    sentinel.res_id[:] = int(res_id)
    handled = {
        "chain_id",
        "res_name",
        "atom_name",
        "element",
        "coord",
        "hetero",
        "res_id",
    }
    for col, default in (
        ("ins_code", K.DEFAULT_INS_CODE),
        ("occupancy", K.DEFAULT_OCCUPANCY),
        ("b_factor", K.DEFAULT_B_FACTOR),
        ("altloc_id", K.DEFAULT_ALTLOC_ID),
        ("charge", K.DEFAULT_CHARGE),
    ):
        if col in have:
            sentinel.get_annotation(col)[:] = default
            handled.add(col)
    if chain_type is not None:
        if "chain_type" in have:
            sentinel.chain_type[:] = np.int8(chain_type)
            handled.add("chain_type")
        if "is_polymer" in have:
            sentinel.is_polymer[:] = int(chain_type) in {
                int(c) for c in ChainTypeInfo.POLYMERS
            }
            handled.add("is_polymer")
    if "label_entity_id" in have and chain_id != array.chain_id[src]:
        sentinel.label_entity_id[:] = int(array.label_entity_id.max()) + 1
    S_SEGMIN.set_annotation(sentinel, np.array([seg_min], dtype=int))
    S_SEGMAX.set_annotation(sentinel, np.array([seg_max], dtype=int))
    sentinel.set_annotation(SEG_UID, np.array([uid], dtype=np.int64))
    handled |= {S_SEGMIN.full_name, S_SEGMAX.full_name, SEG_UID}
    for sa in (
        STANDARD_ANNOTATIONS
    ):  # structure-dependent defaults are regenerated, not copied
        if sa in (S_SEGMIN, S_SEGMAX):
            continue
        names = (sa.full_name, *sa.aliases)
        if any(n in have for n in names):
            present = sentinel.get_annotation_categories(n_body=sa.n_body)
            for n in names:
                if n in present:
                    sentinel.del_annotation(n, n_body=sa.n_body)
            sa.set_annotation(sentinel, sa.default_annotation(sentinel))
            handled.add(sa.full_name)
    return sentinel, handled


def _insert_res_id(array: Any, position: int, key: str, value: Any) -> tuple[int, bool]:
    idx = np.flatnonzero(array.get_annotation(key) == value)
    if len(idx) == 0:
        message = "Cannot compute insert res_id: selected chain instance has no atoms."
        raise ValueError(message)
    if not np.all(np.diff(array.res_id[idx]) >= 0):
        message = "res_ids must be monotonically increasing within chain"
        raise AssertionError(message)
    before = int(np.sum(idx < position))
    if before > 0:
        prev = int(array.res_id[idx[before - 1]])
        if len(idx) - before > 0:
            nxt = int(array.res_id[idx[before]])
            if nxt > prev + 1:
                return nxt - 1, False
        return prev + 1, True
    first = int(array.res_id[idx[0]])
    return (first - 1, False) if first > 0 else (first, True)


def _flanking(array: Any, sentinel: int, key: str) -> tuple[int | None, int | None]:
    if "chain_type" not in array.get_annotation_categories():
        return None, None
    names = ChainTypeInfo.ATOMS_AT_POLYMER_BOND.get(
        ChainType(int(array.chain_type[sentinel]))
    )
    if names is None:
        return None, None
    term, start = names
    vals = array.get_annotation(key)
    chain = vals[sentinel]
    bounds = array.get_residue_starts(add_exclusive_stop=True)
    starts, stops = bounds[:-1], bounds[1:]
    r = int(np.searchsorted(starts, sentinel, side="right")) - 1
    expandable = S_SEGMIN.mask(array)

    def pick(res: int, atom: str) -> int | None:
        s, e = int(starts[res]), int(stops[res])
        if vals[s] != chain:
            return None
        for ai in range(s, e):
            if array.atom_name[ai] == atom or (e - s == 1 and expandable[ai]):
                return ai
        return None

    return (pick(r - 1, term) if r > 0 else None), (
        pick(r + 1, start) if r < len(starts) - 1 else None
    )


def _install_bonds(array: Any, sentinel: int, key: str) -> None:
    prev, nxt = _flanking(array, sentinel, key)
    if prev is None and nxt is None:
        return
    existing = {
        (min(int(b[0]), int(b[1])), max(int(b[0]), int(b[1])))
        for b in array.bonds.as_array()
    }
    if (
        prev is not None
        and nxt is not None
        and (min(prev, nxt), max(prev, nxt)) in existing
    ):
        array.bonds.remove_bond(prev, nxt)
    if prev is not None and (min(prev, sentinel), max(prev, sentinel)) not in existing:
        array.bonds.add_bond(prev, sentinel, BondType.SINGLE)
    if nxt is not None and (min(sentinel, nxt), max(sentinel, nxt)) not in existing:
        array.bonds.add_bond(sentinel, nxt, BondType.SINGLE)


def _renumber(array: Any) -> None:
    have = set(array.get_annotation_categories())
    group = "chain_iid" if "chain_iid" in have else "chain_id"
    if "atom_id" in have:
        add_global_atom_id_annotation(array)
    if "token_id" in have:
        array.del_annotation("token_id")
        add_global_token_id_annotation(array)
    if "within_chain_res_idx" in have:
        array.set_annotation(
            "within_chain_res_idx", _within_group_res_idx(array, group)
        )
    if "within_chain_source_res_idx" in have:
        array.set_annotation(
            "within_chain_source_res_idx", _within_group_source_res_idx(array, group)
        )
    if "within_poly_res_idx" in have:
        array.set_annotation("within_poly_res_idx", _within_poly_res_idx(array))
    if "is_chain_start" in have:
        ensure_annotations(array, "is_chain_start")
    for cond in (C_CTR, C_NTR):
        if cond.full_name in have:
            cond.set_annotation(array, cond.default_annotation(array))


def insert_expandable_segment(
    array: Any,
    seg_min: int,
    seg_max: int,
    atom_idx: int | None = None,
    insert_before: bool = True,
    new_chain: bool = False,
    new_chain_id: str | None = None,
    new_chain_type: Any = None,
) -> Any:
    array = as_atom_array_plus(array)
    n = array.array_length()
    if n == 0:
        message = "Cannot insert an expandable segment into an empty array."
        raise ValueError(message)
    if seg_min < 0:
        message = f"seg_min must be >= 0, got {seg_min}."
        raise ValueError(message)
    if seg_max < seg_min:
        message = f"seg_max ({seg_max}) must be >= seg_min ({seg_min})."
        raise ValueError(message)
    if new_chain and atom_idx is not None:
        message = "Specify either atom_idx (existing-chain insertion) OR new_chain=True, not both."
        raise ValueError(message)
    if not new_chain and atom_idx is None:
        message = "atom_idx is required when new_chain=False."
        raise ValueError(message)
    original = set(array.get_annotation_categories())
    key = "chain_iid" if "chain_iid" in original else "chain_id"
    needs_shift = False
    if new_chain:
        if not new_chain_id or new_chain_type is None:
            message = (
                "new_chain_id and new_chain_type are required when new_chain=True."
            )
            raise ValueError(message)
        chain_type = ChainType.as_enum(new_chain_type)
        position, src, chain_id, res_id, value = n, n - 1, new_chain_id, 1, new_chain_id
    else:
        if not (0 <= atom_idx < n):
            message = f"atom_idx={atom_idx} is out of range [0, {n})."
            raise ValueError(message)
        bounds = array.get_residue_starts(add_exclusive_stop=True)
        r = int(np.searchsorted(bounds[:-1], atom_idx, side="right")) - 1
        rs, re = int(bounds[r]), int(bounds[r + 1])
        if insert_before and atom_idx != rs:
            message = f"atom_idx={atom_idx} is not the first atom of its residue (residue spans [{rs}, {re})) -- insert_before=True requires it to be."
            raise ValueError(message)
        if not insert_before and atom_idx != re - 1:
            message = f"atom_idx={atom_idx} is not the last atom of its residue (residue spans [{rs}, {re})) -- insert_before=False requires it to be."
            raise ValueError(message)
        position = atom_idx if insert_before else atom_idx + 1
        src, chain_id = atom_idx, str(array.chain_id[atom_idx])
        value = array.get_annotation(key)[atom_idx]
        res_id, needs_shift = _insert_res_id(array, position, key, value)
        chain_type = None
    for sa in (S_SEGMIN, S_SEGMAX):
        if not sa.has_annotation(array):
            sa.set_annotation(array, sa.default_annotation(array))
    if SEG_UID not in array.get_annotation_categories():
        array.set_annotation(SEG_UID, np.full(n, -1, dtype=np.int64))
    uid = int(array.get_annotation(SEG_UID).max()) + 1
    sentinel, _ = _make_sentinel(
        array, src, seg_min, seg_max, chain_id, res_id, uid, chain_type
    )
    result = insert_atoms(
        array,
        [sentinel],
        [position],
        on_annotation_mismatch_policy="drop",
        fill_missing_standard_annotations=True,
    )
    if not new_chain:
        if needs_shift:
            to_shift = (
                (result.get_annotation(key) == value)
                & (np.arange(len(result)) > position)
                & (result.res_id >= res_id)
            )
            result.res_id[to_shift] += 1
        _install_bonds(result, position, key)
    if {
        "pn_unit_id",
        "molecule_id",
        "chain_entity",
        "pn_unit_entity",
        "molecule_entity",
    } & original:
        result = add_id_and_entity_annotations(result, overwrite=True)
    if (
        "transformation_id" in result.get_annotation_categories()
        and {"chain_iid", "pn_unit_iid", "molecule_iid"} & original
    ):
        result = add_iid_annotations(result, overwrite=True)
    _renumber(result)
    for name in ANNOTATOR_REGISTRY:
        if name in original and name != "chain_type":
            if name in result.get_annotation_categories():
                result.del_annotation(name)
            ensure_annotations(result, name)
    return result


def _ensure_seg_uids(array: Any, is_sentinel: np.ndarray) -> None:
    if SEG_UID not in array.get_annotation_categories():
        array.set_annotation(SEG_UID, np.full(len(array), -1, dtype=np.int64))
    uid = array.get_annotation(SEG_UID)
    missing = is_sentinel & (uid == -1)
    if missing.any():
        nxt = int(uid.max()) + 1
        for i in np.flatnonzero(missing):
            uid[i] = nxt
            nxt += 1
        array.set_annotation(SEG_UID, uid)


def _realized_stubs(template: Any, sentinel: int, n: int) -> Any:
    from foldjet.data.structure.aw_funcs import concatenate_atom_array_plus

    stub = template[sentinel : sentinel + 1]
    stub.res_name = np.array([K.MASKED])
    stub.element = np.array(["X"])
    stubs = concatenate_atom_array_plus([stub] * n)
    for i in range(n - 1):
        stubs.bonds.add_bond(i, i + 1, BondType.SINGLE)
    return stubs


_DEFAULT_SEED: int | None = None
_CALLS = 0


def set_default_seed(seed: int | None) -> None:
    """The run's ``--seed``: the draws of a ``realize_expandable_segments`` call without ``rng`` derive from it."""
    global _DEFAULT_SEED, _CALLS
    _DEFAULT_SEED, _CALLS = seed, 0


def _run_rng() -> np.random.Generator:
    """A private generator derived (``foldjet.runtime.utils.seed``) from the run's seed and the number of earlier calls.

    The seed is the one given to :func:`set_default_seed`, else the ``seed=N`` override of the generation driver's argv.
    NumPy's global stream is never read.
    """
    global _CALLS  # noqa: PLW0603
    import re
    import sys

    from foldjet.runtime.utils.seed import numpy_rng

    seed = _DEFAULT_SEED
    if seed is None:
        hit = [m.group(1) for a in sys.argv if (m := re.fullmatch(r"\+?seed=(\d+)", a))]
        if not hit:
            message = "realize_expandable_segments needs rng=, or the run's seed: call aw_expseg.set_default_seed(seed) (or pass seed=N to the driver)"
            raise ValueError(message)
        seed = int(hit[-1])
    _CALLS += 1
    return numpy_rng(seed, "expandable_segments", _CALLS)


def realize_expandable_segments(
    array: Any, rng: np.random.Generator | None = None
) -> Any:
    """Replace every expandable-segment sentinel by a drawn number of masked residues (0 removes the sentinel)."""
    array = as_atom_array_plus(array)
    if not S_SEGMIN.has_annotation(array):
        return array
    is_sentinel = S_SEGMIN.mask(array) & (array.res_name != K.MASKED)
    if not np.array_equal(S_SEGMIN.mask(array), S_SEGMAX.mask(array)):
        message = "S_SEGMIN and S_SEGMAX masks must agree on every atom."
        raise AssertionError(message)
    if not is_sentinel.any():
        return array
    _ensure_seg_uids(array, is_sentinel)
    if rng is None:
        rng = _run_rng()
    lo, hi = S_SEGMIN.annotation(array), S_SEGMAX.annotation(array)
    n_real = {
        int(i): int(rng.integers(int(lo[i]), int(hi[i]) + 1))
        for i in np.flatnonzero(is_sentinel)
    }
    result = array
    key = (
        "chain_iid" if "chain_iid" in result.get_annotation_categories() else "chain_id"
    )
    for idx in sorted(
        n_real, reverse=True
    ):  # right to left keeps the other indices valid
        n = n_real[idx]
        res_id = int(result.res_id[idx])
        chain = result.get_annotation(key)[idx]
        if n == 0:
            prev, nxt = _flanking(result, idx, key)
            keep = np.ones(len(result), bool)
            keep[idx] = False
            result = result[keep]
            if prev is not None and nxt is not None:
                result.bonds.add_bond(prev, nxt - 1, BondType.SINGLE)
            shift = (np.arange(len(result)) >= idx) & (
                result.get_annotation(key) == chain
            )
            result.res_id[shift] -= 1
            continue
        result.res_name[idx] = K.MASKED
        result.element[idx] = "X"
        result.res_id[idx] = res_id
        extra = n - 1
        if extra > 0:
            stubs = _realized_stubs(result, idx, extra)
            stubs.res_id = np.arange(
                res_id + 1, res_id + 1 + extra, dtype=result.res_id.dtype
            )
            result = insert_atoms(result, [stubs], [idx + 1])
            b = result.bonds.as_array()
            touching = (b[:, 0] == idx) | (b[:, 1] == idx)
            nxt_new = None
            for row in b[touching]:
                partner = int(row[1]) if int(row[0]) == idx else int(row[0])
                if partner > idx + extra:
                    nxt_new = partner
                    break
            if nxt_new is not None:
                result.bonds.remove_bond(idx, nxt_new)
                result.bonds.add_bond(idx + extra, nxt_new, BondType.SINGLE)
            result.bonds.add_bond(idx, idx + 1, BondType.SINGLE)
            shift = (np.arange(len(result)) >= idx + 1 + extra) & (
                result.get_annotation(key) == chain
            )
            result.res_id[shift] += extra
    _renumber(result)
    return result
