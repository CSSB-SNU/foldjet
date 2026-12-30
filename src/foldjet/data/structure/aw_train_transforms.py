"""Native training transforms for ``aw_compat`` (design tasks, crop, filters, SASA, mask generator).

Zero ``atomworks`` or ``biotite`` imports: built on :mod:`foldjet.data.structure` primitives
(:mod:`foldjet.data.structure.geom`, :mod:`foldjet.data.structure.aw_transforms`, etc.).
"""

from __future__ import annotations

import abc
import ast
import copy
import functools
import itertools
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

import networkx as nx
import numpy as np
from scipy.spatial import KDTree

from foldjet.data.structure import _aw_constants as K
from foldjet.data.structure import aw_ccd, aw_query, aw_transforms, geom, radii
from foldjet.data.structure import tokens as aw_tokens
from foldjet.data.structure.aw_providers import ChainType, ChainTypeInfo

logger = logging.getLogger(__name__)
Transform = aw_transforms.Transform


def _annot_start_stop_idxs(
    atom_array: Any, annots: Sequence[str], add_exclusive_stop: bool = True
) -> np.ndarray:
    n = len(atom_array)
    if n == 0:
        return (
            np.array([0], dtype=np.int64)
            if add_exclusive_stop
            else np.array([], dtype=np.int64)
        )
    diff = np.zeros(n - 1, dtype=bool)
    for name in annots:
        vals = atom_array.get_annotation(name)
        diff |= vals[1:] != vals[:-1]
    starts = np.concatenate(([0], np.nonzero(diff)[0] + 1))
    return np.concatenate((starts, [n])) if add_exclusive_stop else starts


def _spread_segment_wise(segs: np.ndarray, data: np.ndarray) -> np.ndarray:
    return np.repeat(data, np.diff(segs))


def _apply_and_spread_segment_wise(
    segs: np.ndarray, data: np.ndarray, fn: Callable
) -> np.ndarray:
    n_seg = len(segs) - 1
    if n_seg <= 0:
        return np.empty(0, dtype=data.dtype)
    lengths = np.diff(segs)
    if (
        isinstance(data, np.ndarray)
        and data.ndim == 1
        and segs[0] == 0
        and segs[-1] == len(data)
        and (lengths > 0).all()
    ):
        starts = segs[:-1]
        if fn is np.any or fn is any:
            return np.repeat(
                np.logical_or.reduceat(data.astype(bool, copy=False), starts), lengths
            )
        if fn is np.all or fn is all:
            return np.repeat(
                np.logical_and.reduceat(data.astype(bool, copy=False), starts), lengths
            )
        if fn is np.sum or fn is sum:
            return np.repeat(np.add.reduceat(data, starts), lengths)
        if fn is np.max or fn is max:
            return np.repeat(np.maximum.reduceat(data, starts), lengths)
        if fn is np.min or fn is min:
            return np.repeat(np.minimum.reduceat(data, starts), lengths)
    vals = np.array([fn(data[segs[i] : segs[i + 1]]) for i in range(n_seg)])
    return np.repeat(vals, lengths)


# ---------------------------------------------------------------------------
# General numpy & atom-array helpers
# ---------------------------------------------------------------------------


def unique_by_first_occurrence(arr: np.ndarray) -> np.ndarray:
    _, idx = np.unique(arr, return_index=True)
    return arr[np.sort(idx, kind="mergesort")]


def apply_and_spread(atom_array: Any, annotation: str, fn: Callable) -> np.ndarray:
    vals = atom_array.get_annotation(annotation)
    segs = _annot_start_stop_idxs(
        atom_array, annots=(annotation,), add_exclusive_stop=True
    )
    return _apply_and_spread_segment_wise(segs, vals, fn)


def atom_id_to_atom_idx(atom_array: Any, atom_id: int) -> int:
    matches = np.where(atom_array.atom_id == atom_id)[0]
    if len(matches) == 0:
        msg = f"atom_id {atom_id} not found"
        raise ValueError(msg)
    return int(matches[0])


def atom_id_to_token_idx(atom_array: Any, atom_id: int) -> int:
    idx = atom_id_to_atom_idx(atom_array, atom_id)
    starts = aw_tokens.get_token_starts(atom_array)
    return int(np.searchsorted(starts, idx, side="right") - 1)


def get_af3_token_center_coords(atom_array: Any) -> np.ndarray:
    starts = aw_tokens.get_token_starts(atom_array, add_exclusive_stop=True)
    n = len(starts) - 1
    coords = np.full((n, 3), np.nan, dtype=np.float32)
    atom_names = atom_array.atom_name
    for i in range(n):
        s, e = int(starts[i]), int(starts[i + 1])
        if e - s == 1:
            coords[i] = atom_array.coord[s]
            continue
        names = atom_names[s:e]
        hit = np.where(names == "CA")[0]
        if len(hit) == 0:
            hit = np.where(names == "C1'")[0]
        if len(hit) == 0:
            hit = np.where(np.isfinite(atom_array.coord[s:e]).all(axis=1))[0]
        if len(hit) > 0:
            coords[i] = atom_array.coord[s + int(hit[0])]
    return coords


# ---------------------------------------------------------------------------
# Design tasks
# ---------------------------------------------------------------------------


class DesignTaskABC(Transform, abc.ABC):
    """Abstract base class for design task transforms."""

    def annotate_for_task_selection(self, data: dict) -> dict:
        return data

    @abc.abstractmethod
    def can_apply(self, data: dict) -> bool:
        raise NotImplementedError


class SampleDesignTask(Transform):
    """Samples one eligible design task according to configured frequencies."""

    def __init__(
        self,
        design_tasks: dict[str, dict[str, Any]],
        rng: np.random.Generator | None = None,
    ) -> None:
        self.design_tasks = {
            name: task for name, task in design_tasks.items() if task["frequency"] > 0
        }
        self.rng = rng

    def forward(self, data: dict) -> dict:
        if not self.design_tasks:
            return data
        eligible: list[str] = []
        freqs: list[float] = []
        for name, task in self.design_tasks.items():
            data = task["transform"].annotate_for_task_selection(data)
            if task["transform"].can_apply(data):
                eligible.append(name)
                freqs.append(float(task["frequency"]))
        if not eligible:
            msg = "No eligible tasks found"
            raise AssertionError(msg)
        probs = np.asarray(freqs, dtype=np.float64)
        probs /= probs.sum()
        choice = self.rng.choice if self.rng is not None else np.random.choice
        data["task"] = {"name": str(choice(eligible, p=probs))}
        return data


# ---------------------------------------------------------------------------
# B-factor & Mirror transforms
# ---------------------------------------------------------------------------


class SetOccToZeroOnBfactor(Transform):
    def __init__(self, bmin: float | None = None, bmax: float | None = None) -> None:
        self.bmin = bmin
        self.bmax = bmax

    def forward(self, data: dict) -> dict:
        if self.bmin is None and self.bmax is None:
            return data
        aa = data["atom_array"]
        bfact = aa.get_annotation("b_factor")
        if self.bmin is not None:
            mask = bfact < self.bmin
            if self.bmax is not None:
                mask = mask | (bfact > self.bmax)
        else:
            mask = bfact > self.bmax
        occ = aa.get_annotation("occupancy").copy()
        occ[mask] = 0.0
        aa.set_annotation("occupancy", occ)
        data["atom_array"] = aa
        return data


_MIRROR_IMAGE_MAPPING = {
    "ALA": "DAL",
    "SER": "DSN",
    "CYS": "DCY",
    "PRO": "DPR",
    "VAL": "DVA",
    "THR": "DTH",
    "LEU": "DLE",
    "ILE": "DIL",
    "ASN": "DSG",
    "ASP": "DAS",
    "MET": "MED",
    "GLN": "DGN",
    "GLU": "DGL",
    "LYS": "DLY",
    "HIS": "DHI",
    "PHE": "DPN",
    "ARG": "DAR",
    "TYR": "DTY",
    "TRP": "DTR",
    "GLY": "GLY",
}


class RandomlyMirrorInputs(Transform):
    def __init__(self, mirror_prob: float = 0.0) -> None:
        self.mirror_prob = mirror_prob

    def forward(self, data: dict) -> dict:
        aa = data["atom_array"]
        ct = aa.chain_type
        if (
            (ct == ChainType.DNA).any()
            or (ct == ChainType.RNA).any()
            or (ct == ChainType.DNA_RNA_HYBRID).any()
        ):
            return data
        if np.random.rand() > self.mirror_prob:
            return data
        renamed: dict[str, str] = {}
        starts = aa.get_residue_starts(add_exclusive_stop=True)
        for i in range(len(starts) - 1):
            r_i, r_j = int(starts[i]), int(starts[i + 1])
            resname = str(aa.res_name[r_i])
            if resname in _MIRROR_IMAGE_MAPPING:
                aa.res_name[r_i:r_j] = _MIRROR_IMAGE_MAPPING[resname]
            elif r_j - r_i >= 3:
                if resname not in renamed:
                    renamed[resname] = f"L:{len(renamed)}"
                aa.res_name[r_i:r_j] = renamed[resname]
        aa.coord = aa.coord * np.array([1.0, 1.0, -1.0], dtype=aa.coord.dtype)
        return data


# ---------------------------------------------------------------------------
# Filters & RandomAtomizeResidues
# ---------------------------------------------------------------------------


def remove_unresolved_pn_units(atom_array: Any) -> Any:
    if len(atom_array) == 0:
        return atom_array
    keep = np.zeros(len(atom_array), dtype=bool)
    for iid in np.unique(atom_array.pn_unit_iid):
        m = atom_array.pn_unit_iid == iid
        if (atom_array.occupancy[m] > 0).any():
            keep |= m
    return atom_array[keep]


class RemoveUnresolvedPNUnits(Transform):
    def forward(self, data: dict) -> dict:
        data["atom_array"] = remove_unresolved_pn_units(data["atom_array"])
        return data


class FilterToSpecifiedPNUnits(Transform):
    def __init__(
        self,
        extra_info_key_with_pn_unit_iids_to_keep: str = "all_pn_unit_iids_after_processing",
    ) -> None:
        self.pn_unit_iid_key = extra_info_key_with_pn_unit_iids_to_keep

    def forward(self, data: dict) -> dict:
        extra = data.get("extra_info")
        if not extra or self.pn_unit_iid_key not in extra:
            return data
        val = extra[self.pn_unit_iid_key]
        iids = ast.literal_eval(val) if isinstance(val, str) else val
        aa = data["atom_array"]
        data["atom_array"] = aa[np.isin(aa.pn_unit_iid, iids)]
        return data


class RemovePolymersWithTooFewResolvedResidues(Transform):
    def __init__(self, min_residues: int = 4) -> None:
        self.min_residues = min_residues

    def forward(self, data: dict) -> dict:
        aa = data["atom_array"]
        for iid in np.unique(aa.pn_unit_iid[aa.is_polymer]):
            n_res = len(
                np.unique(aa.res_id[(aa.pn_unit_iid == iid) & (aa.occupancy != 0)])
            )
            if n_res < self.min_residues:
                aa = aa[aa.pn_unit_iid != iid]
        data["atom_array"] = aa
        return data


class HandleUndesiredResTokens(Transform):
    def __init__(
        self,
        undesired_res_tokens: Sequence[str],
        undesired_tokens_never_map: Sequence[str] | None = None,
    ) -> None:
        self.undesired_res_tokens = tuple(undesired_res_tokens)
        self.undesired_tokens_never_map = tuple(undesired_tokens_never_map or ())

    @functools.lru_cache(maxsize=1000)  # noqa: B019
    def _map_to_canonical(
        self,
        res_name: str,
        chain_type: int,
        has_hydrogens: bool,
        atom_name: tuple[str, ...],
    ) -> tuple[np.ndarray, str]:
        ct = ChainType(chain_type)
        unknown = (
            "UNK"
            if ct in ChainTypeInfo.PROTEINS
            else ("DN" if ct == ChainType.DNA else "N")
        )
        candidates = (unknown,)
        for cand in candidates:
            try:
                tmpl = aw_ccd.residue(cand)
            except Exception:  # noqa: BLE001, S112 - a code the CCD does not have is skipped
                continue
            if not has_hydrogens:
                tmpl = tmpl[~np.isin(tmpl.element, K.HYDROGEN_LIKE_SYMBOLS)]
            req = tmpl.atom_name[
                ~np.isin(tmpl.atom_name, ["OXT", "HXT", "OP3", "HOP3"])
            ]
            if np.all(np.isin(req, atom_name)):
                return np.isin(atom_name, tmpl.atom_name), cand
        return np.ones(len(atom_name), dtype=bool), res_name

    def forward(self, data: dict) -> dict:
        aa = data["atom_array"]
        if "atomize" not in aa.get_annotation_categories():
            aa.set_annotation("atomize", np.zeros(len(aa), dtype=bool))
        to_remove = np.isin(aa.res_name, self.undesired_res_tokens)
        to_remove &= ~(
            aa.is_polymer & np.isin(aa.res_name, self.undesired_tokens_never_map)
        )

        is_non_poly = to_remove & ~aa.is_polymer
        if np.any(is_non_poly):
            to_remove |= np.isin(aa.pn_unit_iid, np.unique(aa.pn_unit_iid[is_non_poly]))

        is_poly = to_remove & aa.is_polymer
        if np.any(is_poly):
            segs = aw_tokens.get_token_starts(aa, add_exclusive_stop=True)
            starts, stops = segs[:-1], segs[1:]
            for t_idx in np.where(is_poly[starts])[0]:
                s, e = int(starts[t_idx]), int(stops[t_idx])
                old = str(aa.res_name[s])
                has_h = bool(np.isin(aa.element[s:e], K.HYDROGEN_LIKE_SYMBOLS).any())
                keep, new_name = self._map_to_canonical(
                    old, int(aa.chain_type[s]), has_h, tuple(aa.atom_name[s:e])
                )
                if new_name == old:
                    aa.atomize[s:e] = True
                to_remove[s:e] = ~keep
                aa.res_name[s:e] = new_name

        data["atom_array"] = aa[~to_remove]
        return data


class RandomAtomizeResidues(Transform):
    def __init__(
        self,
        p_atomize: float | Mapping[str, float],
        res_names: list[str] | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.p_atomize = (
            dict(p_atomize) if isinstance(p_atomize, Mapping) else p_atomize
        )
        self.res_names = res_names
        self.rng = rng

    def forward(self, data: dict) -> dict:
        aa = data["atom_array"]
        rng = self.rng or np.random
        segs = aa.get_residue_starts(add_exclusive_stop=True)
        r_names = aa.res_name[segs[:-1]]
        targets = (
            list(self.p_atomize)
            if isinstance(self.p_atomize, Mapping)
            else (
                self.res_names
                or list(K.STANDARD_AA) + list(K.STANDARD_RNA) + list(K.STANDARD_DNA)
            )
        )
        is_target = np.isin(r_names, targets)
        res_mask = np.zeros(len(r_names), dtype=bool)
        if np.any(is_target):
            idxs = np.where(is_target)[0]
            rv = rng.random(len(idxs))
            probs = (
                np.array([self.p_atomize[str(n)] for n in r_names[idxs]])
                if isinstance(self.p_atomize, Mapping)
                else self.p_atomize
            )
            res_mask[idxs[rv < probs]] = True
        atom_mask = _spread_segment_wise(segs, res_mask)
        cur = (
            aa.get_annotation("atomize")
            if "atomize" in aa.get_annotation_categories()
            else np.zeros(len(aa), dtype=bool)
        )
        aa.set_annotation("atomize", cur | atom_mask)
        data["atom_array"] = aa
        return data


# ---------------------------------------------------------------------------
# Cropping (AF3 contiguous & spatial)
# ---------------------------------------------------------------------------


def sample_dynamic_crop_size(
    crop_size: int | None,
    crop_size_range: tuple[int, int] | tuple[float, float] | None,
    reference_length: int | None = None,
    max_crop_size: int | None = None,
    p_no_subcrop: float = 0.0,
) -> int:
    if crop_size_range is None:
        assert crop_size is not None
        return int(crop_size)
    if p_no_subcrop > 0.0 and np.random.random() < p_no_subcrop:
        return int(max_crop_size if max_crop_size is not None else crop_size_range[1])
    lo, hi = crop_size_range
    if isinstance(lo, float):
        assert reference_length is not None
        lo, hi = lo * reference_length, hi * reference_length
    lo_i, hi_i = int(np.ceil(lo)), int(np.floor(hi))
    hi_i = max(hi_i, lo_i)
    sampled = int(np.random.randint(lo_i, hi_i + 1))
    if max_crop_size is not None:
        sampled = min(sampled, int(max_crop_size))
    return max(sampled, 1)


def compute_local_hash(atom_array: Any, radius: float = 6.0) -> np.ndarray:
    n = len(atom_array)
    valid = ~np.isnan(atom_array.coord).any(axis=-1)
    out = np.zeros(n, dtype=int)
    if valid.any():
        tree = KDTree(atom_array.coord[valid])
        out[valid] = tree.query_ball_point(
            atom_array.coord[valid], r=radius, return_length=True
        )
    return out


def get_spatial_crop_center(
    atom_array: Any,
    query_pn_unit_iids: Sequence[str],
    cutoff_distance: float = 15.0,
    raise_if_missing_crop_center: bool = True,
    raise_if_missing_query: bool | None = None,
) -> np.ndarray:
    if raise_if_missing_query is not None:
        raise_if_missing_crop_center = raise_if_missing_query
    is_query = np.isin(atom_array.pn_unit_iid, query_pn_unit_iids)
    is_occ = atom_array.occupancy > 0
    if not raise_if_missing_crop_center:
        avail = np.unique(atom_array.pn_unit_iid[is_query])
        if len(avail) == 1 and len(query_pn_unit_iids) > 1:
            query_pn_unit_iids = list(avail)
        elif len(avail) == 0:
            query_pn_unit_iids = list(
                np.random.choice(np.unique(atom_array.pn_unit_iid), size=1)
            )
        is_query = np.isin(atom_array.pn_unit_iid, query_pn_unit_iids)
    if len(query_pn_unit_iids) == 1:
        can = is_query & is_occ
        if not np.any(can):
            if raise_if_missing_crop_center:
                msg = f"No crop center found for {query_pn_unit_iids}"
                raise AssertionError(msg)
            can = is_query
        return can
    is_iface = np.zeros(len(atom_array), dtype=bool)
    units = {}
    for uid in query_pn_unit_iids:
        m = (atom_array.pn_unit_iid == uid) & is_occ
        if m.any():
            units[uid] = (np.where(m)[0], KDTree(atom_array.coord[m]))
    for u1, u2 in itertools.combinations(units, 2):
        idx1, t1 = units[u1]
        idx2, t2 = units[u2]
        d = t1.sparse_distance_matrix(
            t2, max_distance=cutoff_distance, output_type="coo_matrix"
        )
        if d.nnz:
            is_iface[idx1[np.unique(d.row)]] = True
            is_iface[idx2[np.unique(d.col)]] = True
    can = is_query & is_iface & is_occ
    if not np.any(can):
        if raise_if_missing_crop_center:
            msg = "No crop center found!"
            raise AssertionError(msg)
        can = is_query & is_occ
    return can


def resize_crop_info_if_too_many_atoms(
    crop_info: dict, atom_array: Any, max_atoms: int | None
) -> dict:
    crop_atoms = crop_info["crop_atom_idxs"]
    crop_tokens = crop_info["crop_token_idxs"]
    if max_atoms is None or len(crop_atoms) <= max_atoms:
        return crop_info
    sub = atom_array[crop_atoms]
    t_coords = get_af3_token_center_coords(sub)
    c_idx = crop_info.get("crop_center_atom_idx")
    center = (
        atom_array.coord[int(c_idx)]
        if (c_idx is not None and np.isfinite(c_idx))
        else np.nanmean(t_coords, axis=0)
    )
    dist = np.linalg.norm(t_coords - center, axis=1)
    order = np.argsort(dist)
    n_per = aw_tokens.apply_token_wise(sub, np.ones(len(crop_atoms), dtype=int), np.sum)
    within = np.cumsum(n_per[order]) <= max_atoms
    cutoff = int(np.max(np.where(within))) + 1 if within.any() else 1
    kept_tokens = crop_tokens[order[:cutoff]]
    chosen = np.zeros(aw_tokens.get_token_count(atom_array), dtype=bool)
    chosen[kept_tokens] = True
    crop_info["crop_atom_idxs"] = np.where(
        aw_tokens.spread_token_wise(atom_array, chosen)
    )[0]
    crop_info["crop_token_idxs"] = kept_tokens
    return crop_info


class _CropBase(Transform):
    def __init__(
        self,
        crop_size: int | None = None,
        crop_size_range: tuple[int, int] | tuple[float, float] | None = None,
        max_crop_size: int | None = None,
        p_no_subcrop: float = 0.0,
        annotate_crop_boundary: bool = False,
        crop_boundary_radius: float = 6.0,
        **_kw: Any,
    ) -> None:
        self.crop_size = crop_size
        self.crop_size_range = crop_size_range
        self.max_crop_size = max_crop_size
        self.p_no_subcrop = p_no_subcrop
        self.annotate_crop_boundary = annotate_crop_boundary
        self.crop_boundary_radius = crop_boundary_radius

    def _resolve_crop_size(self, reference_length: int | None = None) -> int:
        return sample_dynamic_crop_size(
            self.crop_size,
            self.crop_size_range,
            reference_length,
            self.max_crop_size,
            self.p_no_subcrop,
        )

    def __call__(self, data: dict) -> dict:
        uncropped = data["atom_array"] if self.annotate_crop_boundary else None
        data = super().__call__(data)
        if (
            self.annotate_crop_boundary
            and uncropped is not None
            and data["atom_array"] is not uncropped
        ):
            aa = data["atom_array"]
            removed = ~np.isnan(uncropped.coord).any(axis=-1)
            removed[data["crop_info"]["crop_atom_idxs"]] = False
            at_b = np.zeros(len(aa), dtype=bool)
            if removed.any():
                valid = ~np.isnan(aa.coord).any(axis=-1)
                tree = KDTree(uncropped.coord[removed])
                at_b[valid] = (
                    tree.query_ball_point(
                        aa.coord[valid], r=self.crop_boundary_radius, return_length=True
                    )
                    > 0
                )
            aa.set_annotation("at_crop_boundary", at_b)
        return data


class CropContiguousLikeAF3(_CropBase):
    requires_previous_transforms: ClassVar[list[str | Transform]] = ["AtomizeByCCDName"]

    def __init__(
        self,
        crop_size: int | None = None,
        crop_size_range: tuple[int, int] | tuple[float, float] | None = None,
        max_crop_size: int | None = None,
        keep_uncropped_atom_array: bool = False,
        max_atoms_in_crop: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            crop_size=crop_size,
            crop_size_range=crop_size_range,
            max_crop_size=max_crop_size,
            **kwargs,
        )
        self.keep_uncropped_atom_array = keep_uncropped_atom_array
        self.max_atoms_in_crop = max_atoms_in_crop

    def forward(self, data: dict) -> dict:
        aa = data["atom_array"]
        n_tokens = aw_tokens.get_token_count(aa)
        csize = self._resolve_crop_size(n_tokens)
        req = n_tokens > csize
        if req:
            iids = np.unique(aa.chain_iid)
            lens = np.array(
                [aw_tokens.get_token_count(aa[aa.chain_iid == c]) for c in iids]
            )
            perm = np.random.permutation(len(iids))
            iids, lens = iids[perm], lens[perm]
            budget, avail = csize, int(lens.sum())
            starts = aw_tokens.get_token_starts(aa)
            tok_mask = np.zeros(len(starts), dtype=bool)
            for c, ln in zip(iids, lens, strict=False):
                if budget == 0:
                    break
                avail -= int(ln)
                mx = min(budget, int(ln))
                mn = min(int(ln), max(0, budget - avail))
                take = int(np.random.randint(mn, mx + 1))
                budget -= take
                st = int(np.random.randint(0, int(ln) - take + 1))
                c_idxs = np.where(aa[starts].chain_iid == c)[0]
                tok_mask[c_idxs[st : st + take]] = True
            atom_mask = aw_tokens.spread_token_wise(aa, tok_mask)
        else:
            atom_mask = np.ones(len(aa), dtype=bool)
            tok_mask = np.ones(n_tokens, dtype=bool)
        info = resize_crop_info_if_too_many_atoms(
            {
                "requires_crop": req,
                "crop_token_idxs": np.where(tok_mask)[0],
                "crop_atom_idxs": np.where(atom_mask)[0],
            },
            aa,
            self.max_atoms_in_crop,
        )
        data["crop_info"] = {
            "type": self.__class__.__name__,
            "crop_size": csize,
            "crop_size_range": self.crop_size_range,
            "max_atoms_in_crop": self.max_atoms_in_crop,
            **info,
        }
        if self.keep_uncropped_atom_array:
            data["crop_info"]["atom_array"] = aa
        data["atom_array"] = aa[info["crop_atom_idxs"]]
        return data


class CropSpatialLikeAF3(_CropBase):
    requires_previous_transforms: ClassVar[list[str | Transform]] = [
        "AddGlobalAtomIdAnnotation",
        "AtomizeByCCDName",
    ]

    def __init__(
        self,
        crop_size: int | None = None,
        crop_size_range: tuple[int, int] | tuple[float, float] | None = None,
        max_crop_size: int | None = None,
        jitter_scale: float = 1e-3,
        crop_center_cutoff_distance: float = 15.0,
        keep_uncropped_atom_array: bool = False,
        force_crop: bool = False,
        max_atoms_in_crop: int | None = None,
        raise_if_missing_crop_center: bool = True,
        raise_if_missing_query: bool | None = None,
        **kwargs: Any,
    ) -> None:
        if raise_if_missing_query is not None:
            raise_if_missing_crop_center = raise_if_missing_query
        super().__init__(
            crop_size=crop_size,
            crop_size_range=crop_size_range,
            max_crop_size=max_crop_size,
            **kwargs,
        )
        self.jitter_scale = jitter_scale
        self.crop_center_cutoff_distance = crop_center_cutoff_distance
        self.keep_uncropped_atom_array = keep_uncropped_atom_array
        self.force_crop = force_crop
        self.max_atoms_in_crop = max_atoms_in_crop
        self.raise_if_missing_crop_center = raise_if_missing_crop_center

    def forward(self, data: dict) -> dict:
        aa = data["atom_array"]
        q_iids = data.get("query_pn_unit_iids") or list(np.unique(aa.pn_unit_iid))
        segs = aw_tokens.get_token_starts(aa, add_exclusive_stop=True)
        n_tokens = len(segs) - 1
        csize = self._resolve_crop_size(
            n_tokens if self.crop_size_range is not None else None
        )
        req = n_tokens > csize
        if self.force_crop or req:
            can = get_spatial_crop_center(
                aa,
                q_iids,
                self.crop_center_cutoff_distance,
                self.raise_if_missing_crop_center,
            )
            c_aid = int(np.random.choice(aa[can].atom_id))
            c_aidx = atom_id_to_atom_idx(aa, c_aid)
            c_tidx = atom_id_to_token_idx(aa, c_aid)
            tc = get_af3_token_center_coords(aa)
            if self.jitter_scale > 0:
                tc = tc + np.random.normal(scale=self.jitter_scale, size=tc.shape)
            valid = np.isfinite(tc).all(axis=1)
            tree = KDTree(tc[valid])
            _, nn = tree.query(tc[c_tidx], k=min(csize, int(valid.sum())), p=2)
            nn = np.atleast_1d(nn)
            nn = nn[nn < tree.n]
            tok_mask = np.zeros(n_tokens, dtype=bool)
            tok_mask[np.where(valid)[0][nn]] = True
            atom_mask = aw_tokens.spread_token_wise(aa, tok_mask, token_starts=segs)
        else:
            c_aid = c_aidx = c_tidx = np.nan
            atom_mask = np.ones(len(aa), dtype=bool)
            tok_mask = np.ones(n_tokens, dtype=bool)
        info = resize_crop_info_if_too_many_atoms(
            {
                "requires_crop": req,
                "crop_center_atom_id": c_aid,
                "crop_center_atom_idx": c_aidx,
                "crop_center_token_idx": c_tidx,
                "crop_token_idxs": np.where(tok_mask)[0],
                "crop_atom_idxs": np.where(atom_mask)[0],
            },
            aa,
            self.max_atoms_in_crop,
        )
        data["crop_info"] = {
            "type": self.__class__.__name__,
            "crop_size": csize,
            "crop_size_range": self.crop_size_range,
            "crop_center_cutoff_distance": self.crop_center_cutoff_distance,
            "max_atoms_in_crop": self.max_atoms_in_crop,
            **info,
        }
        if self.keep_uncropped_atom_array:
            data["crop_info"]["atom_array"] = aa
        data["atom_array"] = aa[info["crop_atom_idxs"]]
        return data


# ---------------------------------------------------------------------------
# SASA / RASA (native C++ Shrake-Rupley via foldjet.data.structure.geom.sasa)
# ---------------------------------------------------------------------------

_ELEMENT_VDW_RADII: dict[str, float] = {
    "SC": 2.58,
    "TI": 2.46,
    "V": 2.42,
    "CR": 2.45,
    "Y": 2.75,
    "ZR": 2.52,
    "NB": 2.56,
    "TC": 2.44,
    "RH": 2.44,
    "PD": 2.15,
    "AG": 2.53,
    "CD": 2.49,
    "LA": 2.98,
    "CE": 2.88,
    "PR": 2.92,
    "ND": 2.95,
    "SM": 2.90,
    "EU": 2.87,
    "GD": 2.83,
    "TB": 2.79,
    "DY": 2.87,
    "HO": 2.81,
    "ER": 2.83,
    "TM": 2.79,
    "YB": 2.80,
    "LU": 2.74,
    "HF": 2.63,
    "TA": 2.53,
    "RE": 2.49,
    "OS": 2.48,
    "IR": 2.41,
    "HG": 2.45,
    "AC": 2.80,
    "TH": 2.93,
    "PA": 2.88,
    "U": 2.71,
    "NP": 2.82,
    "PU": 2.81,
    "AM": 2.83,
    "CM": 3.05,
    "BK": 3.40,
    "CF": 3.05,
    "ES": 2.70,
}


def _elem_radius(elem: str) -> float:
    r = _ELEMENT_VDW_RADII.get(elem) or radii.vdw_radius_single(elem)
    return float(r) if r is not None else 1.7


_AUTO_RADIUS_CACHE: dict[tuple[str, str, str], float] = {}


def _radii_auto(atom_array: Any) -> np.ndarray:
    cache = _AUTO_RADIUS_CACHE
    triples = list(
        zip(
            atom_array.res_name.tolist(),
            atom_array.atom_name.tolist(),
            atom_array.element.tolist(),
            strict=False,
        )
    )
    out = np.empty(len(triples), dtype=np.float32)
    for i, t in enumerate(triples):
        r = cache.get(t)
        if r is None:
            rv = radii.vdw_radius_protor(t[0], t[1])
            r = float(rv) if rv is not None else _elem_radius(t[2])
            cache[t] = r
        out[i] = r
    return out


def _radii_elem(atom_array: Any) -> np.ndarray:
    elems = atom_array.element
    cache = {e: _elem_radius(str(e)) for e in np.unique(elems)}
    return np.array([cache[e] for e in elems], dtype=np.float32)


def calculate_atomwise_sasa(
    atom_array: Any,
    probe_radius: float = 1.4,
    atom_radii: str | np.ndarray = "auto",
    point_number: int = 100,
    occlusion_mask: np.ndarray | None = None,
    sasa_mask: np.ndarray | None = None,
) -> np.ndarray:
    n = len(atom_array)
    if occlusion_mask is None:
        occlusion_mask = np.ones(n, dtype=bool)
    if sasa_mask is None:
        sasa_mask = occlusion_mask
    occ = occlusion_mask & np.isfinite(atom_array.coord).all(axis=-1)
    out = np.full(n, np.nan, dtype=float)
    if not (sasa_mask & occ).any():
        return out
    sub = atom_array[occ]
    sub_mask = sasa_mask[occ]
    if isinstance(atom_radii, str) and atom_radii in ("auto", "element"):
        r_vals = _radii_auto(sub) if atom_radii == "auto" else _radii_elem(sub)
        vals = geom.sasa(
            sub,
            probe_radius=probe_radius,
            vdw_radii=r_vals,
            point_number=point_number,
            atom_filter=sub_mask,
            ignore_ions=False,
        )
    else:
        r_arg = atom_radii[occ] if isinstance(atom_radii, np.ndarray) else atom_radii
        vals = geom.sasa(
            sub,
            probe_radius=probe_radius,
            vdw_radii=r_arg,
            point_number=point_number,
            atom_filter=sub_mask,
        )
    out[occ] = vals
    return out


def calculate_atomwise_rasa(
    atom_array: Any,
    probe_radius: float = 1.4,
    atom_radii: str | np.ndarray = "auto",
    point_number: int = 100,
    occlusion_mask: np.ndarray | None = None,
    sasa_mask: np.ndarray | None = None,
) -> np.ndarray:
    n = len(atom_array)
    if isinstance(atom_radii, str) and atom_radii in ("auto", "element"):
        r_full = (
            _radii_auto(atom_array) if atom_radii == "auto" else _radii_elem(atom_array)
        )
        sasa = calculate_atomwise_sasa(
            atom_array, probe_radius, r_full, point_number, occlusion_mask, sasa_mask
        )
    else:
        r_full = atom_radii
        sasa = calculate_atomwise_sasa(
            atom_array,
            probe_radius,
            atom_radii,
            point_number,
            occlusion_mask,
            sasa_mask,
        )
    has = np.isfinite(sasa)
    rasa = np.full(n, np.nan, dtype=float)
    if not has.any():
        return rasa
    r = r_full[has] if isinstance(r_full, np.ndarray) else _radii_auto(atom_array[has])
    rasa[has] = sasa[has] / (4.0 * np.pi * (r + probe_radius) ** 2)
    return rasa


# ---------------------------------------------------------------------------
# Mask generator (seed-grow-merge)
# ---------------------------------------------------------------------------


def _bond_graph(atom_array: Any) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(len(atom_array)))
    if atom_array.bonds is not None:
        for i, j, _ in atom_array.bonds.as_array():
            g.add_edge(int(i), int(j))
    return g


class SampleSeed(abc.ABC):
    def __init__(
        self,
        is_eligible: str | np.ndarray | None = None,
        avoid_same: tuple[str, ...] | str | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.is_eligible = (
            aw_query.QueryExpression(is_eligible)
            if isinstance(is_eligible, str)
            else is_eligible
        )
        self.avoid_same = (avoid_same,) if isinstance(avoid_same, str) else avoid_same
        self.rng = rng

    def _get_is_eligible(self, atom_array: Any) -> np.ndarray:
        if self.is_eligible is None:
            m = np.ones(len(atom_array), dtype=bool)
        elif isinstance(self.is_eligible, aw_query.QueryExpression):
            m = self.is_eligible.mask(atom_array)
        else:
            m = self.is_eligible
        if not m.any():
            msg = f"No eligible indices found with filters: {self.is_eligible}"
            raise ValueError(msg)
        return m

    def _get_already_sampled(
        self, atom_array: Any, total_mask: np.ndarray
    ) -> np.ndarray:
        if self.avoid_same is not None:
            segs = _annot_start_stop_idxs(
                atom_array, annots=self.avoid_same, add_exclusive_stop=True
            )
            return _apply_and_spread_segment_wise(segs, total_mask, np.any)
        return total_mask

    @abc.abstractmethod
    def __call__(
        self, atom_array: Any, total_mask: np.ndarray, all_masks: list[np.ndarray]
    ) -> int:
        raise NotImplementedError


class SampleUniformly(SampleSeed):
    def __call__(
        self, atom_array: Any, total_mask: np.ndarray, all_masks: list[np.ndarray]
    ) -> int:
        avail = np.where(
            self._get_is_eligible(atom_array)
            & ~self._get_already_sampled(atom_array, total_mask)
        )[0]
        if len(avail) == 0:
            msg = "No available indices to sample from."
            raise ValueError(msg)
        choice = self.rng.choice if self.rng is not None else np.random.choice
        return int(choice(avail))


class SampleWithPotential(SampleSeed):
    def __init__(
        self,
        potential: Callable[[np.ndarray], np.ndarray],
        is_eligible: str | None = None,
        avoid_same: tuple[str, ...] | None = ("chain_iid", "res_name", "res_id"),
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(is_eligible=is_eligible, avoid_same=avoid_same, rng=rng)
        self.potential = potential

    def __call__(
        self, atom_array: Any, total_mask: np.ndarray, all_masks: list[np.ndarray]
    ) -> int:
        nan_c = np.isnan(atom_array.coord).any(axis=1)
        elig = self._get_is_eligible(atom_array)
        sampled = self._get_already_sampled(atom_array, total_mask)
        avail = np.where(elig & ~sampled & ~nan_c)[0]
        if len(avail) == 0:
            msg = "No available indices to sample from."
            raise ValueError(msg)
        s_idxs = np.where(sampled & ~nan_c)[0]
        choice = self.rng.choice if self.rng is not None else np.random.choice
        if len(s_idxs) == 0:
            return int(choice(avail))
        dists, _ = KDTree(atom_array.coord[s_idxs]).query(atom_array.coord[avail])
        pots = self.potential(dists)
        probs = pots / np.sum(pots)
        return int(choice(avail, p=probs))


def _seed_to_tip_atom_seed(
    seed: int, atom_array: Any, rng: np.random.Generator | None
) -> int:
    rm = (
        (atom_array.res_id == atom_array.res_id[seed])
        & (atom_array.res_name == atom_array.res_name[seed])
        & (atom_array.chain_id == atom_array.chain_id[seed])
    )
    tips = K.STANDARD_AA_TIP_ATOM_NAMES[str(atom_array.res_name[seed])]
    local = np.where(np.isin(atom_array.atom_name[rm], tips))[0]
    idxs = np.where(rm)[0][local]
    if len(idxs) == 0:
        msg = f"No tip atoms found for residue {atom_array.res_name[seed]}"
        raise ValueError(msg)
    choice = rng.choice if rng is not None else np.random.choice
    return int(choice(idxs))


class SampleTipAtomUniformly(SampleUniformly):
    def __init__(self, **kwargs: Any) -> None:
        if "is_eligible" not in kwargs:
            prots = [c.value for c in ChainType.get_proteins()]
            kwargs["is_eligible"] = (
                f"(chain_type in {prots}) & (occupancy > 0) & (~has_nan_coord())"
            )
        super().__init__(**kwargs)

    def __call__(
        self, atom_array: Any, total_mask: np.ndarray, all_masks: list[np.ndarray]
    ) -> int:
        return _seed_to_tip_atom_seed(
            super().__call__(atom_array, total_mask, all_masks), atom_array, self.rng
        )


class SampleTipAtomWithPotential(SampleWithPotential):
    def __init__(
        self,
        potential: Callable[[np.ndarray], np.ndarray],
        is_eligible: str = "is_tip_atom & (res_min_occupancy > 0)",
        avoid_same: tuple[str, ...] | None = ("chain_id", "res_name", "res_id"),
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(
            potential=potential, is_eligible=is_eligible, avoid_same=avoid_same, rng=rng
        )

    def __call__(
        self, atom_array: Any, total_mask: np.ndarray, all_masks: list[np.ndarray]
    ) -> int:
        return _seed_to_tip_atom_seed(
            super().__call__(atom_array, total_mask, all_masks), atom_array, self.rng
        )


class GrowMask(abc.ABC):
    @abc.abstractmethod
    def __call__(
        self,
        atom_array: Any,
        seed_idx: int,
        total_mask: np.ndarray,
        all_masks: list[np.ndarray],
    ) -> np.ndarray:
        raise NotImplementedError


class GrowToSegment(GrowMask):
    def __init__(
        self,
        require_same_annotation: tuple[str, ...] = (
            "chain_id",
            "res_name",
            "res_id",
            "transformation_id",
        ),
    ) -> None:
        self.require_same_annotation = require_same_annotation

    def __call__(
        self,
        atom_array: Any,
        seed_idx: int,
        total_mask: np.ndarray,
        all_masks: list[np.ndarray],
    ) -> np.ndarray:
        segs = _annot_start_stop_idxs(
            atom_array, annots=self.require_same_annotation, add_exclusive_stop=True
        )
        m = np.zeros(len(atom_array), dtype=bool)
        m[seed_idx] = True
        return _apply_and_spread_segment_wise(segs, m, np.any)


class GrowToSegmentIsland(GrowMask):
    def __init__(
        self,
        segment_has_same_annotation: tuple[str, ...] = (
            "chain_iid",
            "res_name",
            "res_id",
        ),
        require_same_annotation: tuple[str, ...] = ("chain_iid",),
        island_min_size: int = 2,
        island_max_size: int = 10,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.segment_has_same_annotation = segment_has_same_annotation
        self.require_same_annotation = require_same_annotation
        self.island_min_size = island_min_size
        self.island_max_size = island_max_size
        self.rng = rng

    def __call__(
        self,
        atom_array: Any,
        seed_idx: int,
        total_mask: np.ndarray,
        all_masks: list[np.ndarray],
    ) -> np.ndarray:
        regions = _annot_start_stop_idxs(
            atom_array, annots=self.require_same_annotation, add_exclusive_stop=True
        )
        r_idx = int(np.searchsorted(regions[:-1], seed_idx, side="right") - 1)
        r_s, r_e = int(regions[r_idx]), int(regions[r_idx + 1])
        segs = _annot_start_stop_idxs(
            atom_array, annots=self.segment_has_same_annotation, add_exclusive_stop=True
        )
        ss, se = segs[:-1], segs[1:]
        keep = (r_s <= ss) & (r_e >= se)
        ss, se = ss[keep], se[keep]
        s_idx = int(np.searchsorted(ss, seed_idx, side="right") - 1)
        n_seg = len(ss)
        lo_sz, hi_sz = (
            min(self.island_min_size, n_seg),
            min(self.island_max_size, n_seg),
        )
        rint = self.rng.integers if self.rng is not None else np.random.randint
        sz = int(rint(lo_sz, hi_sz + 1)) if lo_sz < hi_sz else lo_sz
        lo_p, hi_p = max(0, s_idx - sz + 1), min(s_idx, n_seg - sz)
        pos = int(rint(lo_p, hi_p + 1)) if lo_p < hi_p else hi_p
        m = np.zeros(len(atom_array), dtype=bool)
        m[int(ss[pos]) : int(se[pos + sz - 1])] = True
        return m


class GrowToTokenIsland(GrowToSegmentIsland):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            segment_has_same_annotation=("token_id",),
            require_same_annotation=("chain_iid",),
            **kwargs,
        )


class GrowByHoppingAlongBondGraph(GrowMask):
    def __init__(
        self,
        n_hops_expected: int = 1,
        require_same_annotation: tuple[str, ...] = (
            "res_name",
            "res_id",
            "chain_id",
            "transformation_id",
        ),
        rng: np.random.Generator | None = None,
        atom_array: Any = None,
    ) -> None:
        self.n_hops_expected = n_hops_expected
        self.require_same_annotation = require_same_annotation
        self.rng = rng
        self.graph = _bond_graph(atom_array) if atom_array is not None else None

    def __call__(
        self,
        atom_array: Any,
        seed_idx: int,
        total_mask: np.ndarray,
        all_masks: list[np.ndarray],
    ) -> np.ndarray:
        allowed = np.ones(len(atom_array), dtype=bool)
        for annot in self.require_same_annotation:
            a = atom_array.get_annotation(annot)
            allowed &= a == a[seed_idx]
        graph = self.graph if self.graph is not None else _bond_graph(atom_array)
        geom_fn = self.rng.geometric if self.rng is not None else np.random.geometric
        n_hops = int(geom_fn(p=1.0 / (1.0 + self.n_hops_expected))) - 1
        paths = nx.single_source_shortest_path_length(
            graph, source=seed_idx, cutoff=n_hops
        )
        m = np.zeros(len(atom_array), dtype=bool)
        for idx in paths:
            if allowed[idx]:
                m[idx] = True
        return m


class CheckBudget(abc.ABC):
    @abc.abstractmethod
    def __call__(
        self, atom_array: Any, total_mask: np.ndarray, all_masks: list[np.ndarray]
    ) -> bool:
        raise NotImplementedError


class CheckAtomBudget(CheckBudget):
    def __init__(self, n_min_atoms: int, n_max_atoms: int) -> None:
        self.n_min_atoms = n_min_atoms
        self.n_max_atoms = n_max_atoms

    def __call__(
        self, atom_array: Any, total_mask: np.ndarray, all_masks: list[np.ndarray]
    ) -> bool:
        n = int(total_mask.sum())
        if n < self.n_min_atoms:
            return False
        if n > self.n_max_atoms:
            all_masks.pop()
            return False
        return True


class CheckResidueBudget(CheckBudget):
    def __init__(
        self, n_min_residues: int, n_max_residues: int, reduce: Callable = np.all
    ) -> None:
        self.n_min_residues = n_min_residues
        self.n_max_residues = n_max_residues
        self.reduce = reduce

    def __call__(
        self, atom_array: Any, total_mask: np.ndarray, all_masks: list[np.ndarray]
    ) -> bool:
        segs = atom_array.get_residue_starts(add_exclusive_stop=True)
        rm = _apply_and_spread_segment_wise(segs, total_mask, self.reduce)
        n = int(rm[segs[:-1]].sum())
        if n < self.n_min_residues:
            return False
        if n > self.n_max_residues:
            all_masks.pop()
            return False
        return True


class CheckTokenBudget(CheckBudget):
    def __init__(self, n_min_tokens: int, n_max_tokens: int) -> None:
        self.n_min_tokens = n_min_tokens
        self.n_max_tokens = n_max_tokens

    def __call__(
        self, atom_array: Any, total_mask: np.ndarray, all_masks: list[np.ndarray]
    ) -> bool:
        segs = aw_tokens.get_token_starts(atom_array, add_exclusive_stop=True)
        tm = _apply_and_spread_segment_wise(segs, total_mask, np.any)
        n = int(tm[segs[:-1]].sum())
        if n < self.n_min_tokens:
            return False
        if n > self.n_max_tokens:
            all_masks.pop()
            return False
        return True


def sample_mask_via_seed_grow_merge(
    atom_array: Any,
    all_masks: list[np.ndarray] | None = None,
    fn_sample_seed: SampleSeed | None = None,
    fn_grow_seed: GrowMask | None = None,
    fn_merge_masks: Callable | None = None,
    fn_check_budget: CheckBudget | None = None,
    max_iterations: int = 100,
) -> tuple[np.ndarray, list[np.ndarray]]:
    if fn_sample_seed is None:
        fn_sample_seed = SampleUniformly()
    n = len(atom_array)
    if not all_masks:
        all_masks = []
        total_mask = np.zeros(n, dtype=bool)
    else:
        all_masks = copy.deepcopy(list(all_masks))
        total_mask = np.logical_or.reduce(all_masks)
    for _ in range(max_iterations):
        try:
            seed_idx = fn_sample_seed(atom_array, total_mask, all_masks)
        except ValueError:
            all_masks.append(total_mask)
            return total_mask, all_masks
        if fn_grow_seed is not None:
            this_mask = fn_grow_seed(atom_array, seed_idx, total_mask, all_masks)
        else:
            this_mask = np.zeros(n, dtype=bool)
            this_mask[seed_idx] = True
        if fn_merge_masks is not None:
            all_masks = fn_merge_masks(
                atom_array, seed_idx, this_mask, total_mask, all_masks
            )
        else:
            all_masks.append(this_mask)
        total_mask = np.logical_or.reduce(all_masks)
        if fn_check_budget is None or fn_check_budget(
            atom_array, total_mask, all_masks
        ):
            return total_mask, all_masks
    return total_mask, all_masks
