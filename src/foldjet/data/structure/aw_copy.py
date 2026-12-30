"""RFD4 ``copy_generated_coordinates_to_input`` as one pass over columns (no per-token loop).

The upstream function walks the input tokens one by one (three ``np.isin`` over full arrays per token, a per-token
residue-annotation scan, one CCD template, one annotation-default pass and one ``insert_atoms`` piece per changed
token).  Here the token loop is the native kernel :func:`foldjet.data.structure.geom.copy_generated_coordinates`; what is
left is column work done once per call:

* tokens whose residue changed and that need atoms (case 3) are grouped by (new residue name, missing atom names,
  chain-level flags); one template piece is built per group by the upstream recipe and reused (kept for the process);
* the piece columns are gathered for all new atoms at once, the residue-level columns come from the input token;
* atoms are deleted / inserted / put in CCD order with one permutation, bonds are renumbered with the same
  permutation and the CCD bonds are added from cached residue layouts.

Covered exactly: the semantics RFD4's generation exercises (input tokens that are masked or changed residues with
residue-level annotation sets identical across the changed tokens, one annotation-column set for all pieces, tokens
sorted, system annotations absent from templates).  Anything else raises :class:`CopyNotSupported`, which the installed
function answers by running upstream's token loop for that call (there is no switch that does so for every call).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from foldjet.data.structure import geom
from foldjet.data.structure.atomarray import AtomArray, BondList
from foldjet.data.structure.plus import (
    STANDARD_ANNOTATIONS,
    AtomArrayPlus,
)

_CHAIN_FLAGS = (
    "chain_type",
    "is_protein",
    "is_nucleic_acid",
    "is_dna",
    "is_rna",
    "is_polymer",
    "is_ligand",
    "atomize",
)


class CopyNotSupported(NotImplementedError):
    """The call is outside what the native copy covers."""


# ------------------------------------------------------------------------------------------
# residue layouts: CCD order and CCD bonds (cached per residue name / atom-name tuple)
# ------------------------------------------------------------------------------------------
_RANK: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}
_BONDS: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}
_CC_TYPE: dict[str, str] = {}
_PEP = ("PEPTIDE LINKING", "L-PEPTIDE LINKING", "D-PEPTIDE LINKING")
_NUC = ("RNA LINKING", "DNA LINKING")


def _residue_starts(
    chain_id: np.ndarray, res_id: np.ndarray, ins_code: np.ndarray, res_name: np.ndarray
) -> np.ndarray:
    n = len(res_id)
    change = np.zeros(n, bool)
    if n:
        change[0] = True
        for col in (chain_id, res_id, ins_code, res_name):
            change[1:] |= col[1:] != col[:-1]
    return np.flatnonzero(change)


def standardize_permutation(
    res_name: np.ndarray,
    atom_name: np.ndarray,
    chain_id: np.ndarray,
    res_id: np.ndarray,
    ins_code: np.ndarray,
) -> np.ndarray:
    """Index array putting the atoms of each residue in CCD order (extras last); ``struc.info.standardize_order``."""
    from foldjet.data.structure.aw_funcs import _ccd_atom_order

    starts = _residue_starts(chain_id, res_id, ins_code, res_name)
    stops = np.append(starts[1:], len(res_name))
    out = np.arange(len(res_name))
    names_all = atom_name.tolist()
    res_all = res_name[starts].tolist()
    for s, e, rn in zip(starts.tolist(), stops.tolist(), res_all, strict=True):
        key = (rn, tuple(names_all[s:e]))
        rank = _RANK.get(key)
        if rank is None:
            names = key[1]
            if len(set(names)) != len(names):
                message = "Residue has duplicate atom names"
                raise ValueError(message)
            ref = {n: i for i, n in enumerate(_ccd_atom_order(rn))}
            r = np.array([ref.get(n, len(ref)) for n in names])
            order = np.argsort(r, kind="stable")
            rank = _RANK[key] = (
                order if (order != np.arange(len(order))).any() else False
            )
        if rank is not False:
            out[s:e] = s + rank
    return out


def _layout_bonds(rn: str, names: tuple[str, ...]) -> np.ndarray:
    from foldjet.data.structure.aw_funcs import _bonds_in_residue

    key = (rn, names)
    rows = _BONDS.get(key)
    if rows is None:
        where: dict[str, list[int]] = {}
        for j, nm in enumerate(names):
            where.setdefault(nm, []).append(j)
        lr = [
            (a, b, bt)
            for (n1, n2), bt in _bonds_in_residue(rn).items()
            for a in where.get(n1, ())
            for b in where.get(n2, ())
        ]
        rows = _BONDS[key] = np.array(lr, dtype=np.int64).reshape(-1, 3)
    return rows


def connect_rows(
    res_name: np.ndarray,
    atom_name: np.ndarray,
    chain_id: np.ndarray,
    res_id: np.ndarray,
    ins_code: np.ndarray,
) -> np.ndarray:
    """Bond rows ``[(i, j, type)]`` of ``struc.bonds.connect_via_residue_names(array, inter_residue=True)``."""
    from foldjet.data.structure.aw_ccd import get_chem_comp_type

    starts = _residue_starts(chain_id, res_id, ins_code, res_name)
    stops = np.append(starts[1:], len(res_name))
    names_all = atom_name.tolist()
    res_all = res_name[starts].tolist()
    rows: list[np.ndarray] = []
    inter: list[np.ndarray] = []
    for s, e, rn in zip(starts.tolist(), stops.tolist(), res_all, strict=True):
        local = _layout_bonds(rn, tuple(names_all[s:e]))
        if len(local):
            chunk = local.copy()
            chunk[:, :2] += s
            rows.append(chunk)
    # inter-residue links between neighbours of one chain
    nres = len(starts)
    types = []
    for rn in res_all:
        t = _CC_TYPE.get(rn)
        if t is None:
            t = _CC_TYPE[rn] = get_chem_comp_type(rn)
        types.append(t)
    if nres > 1:
        c_first, c_next = chain_id[starts[:-1]], chain_id[starts[1:]]
        gap = res_id[starts[1:]].astype(np.int64) - res_id[starts[:-1]]
        ok = np.flatnonzero((c_first == c_next) & (gap <= 1)).tolist()
        for i in ok:
            cur, nxt = types[i], types[i + 1]
            if cur in _PEP and nxt in _PEP:
                c_name, n_name = "C", "N"
            elif cur in _NUC and nxt in _NUC:
                c_name, n_name = "O3'", "P"
            else:
                continue
            s, n, after = int(starts[i]), int(starts[i + 1]), int(stops[i + 1])
            ci = names_all[s:n].index(c_name) if c_name in names_all[s:n] else -1
            ni = (
                names_all[n:after].index(n_name) if n_name in names_all[n:after] else -1
            )
            if ci < 0 or ni < 0:
                continue
            inter.append(np.array([[s + ci, n + ni, 1]], np.int64))
    # biotite: ``intra.merge(inter)`` puts the inter-residue rows first (a shared pair keeps their type)
    parts = [*inter, *rows]
    return np.concatenate(parts) if parts else np.zeros((0, 3), np.int64)


# ------------------------------------------------------------------------------------------
# template pieces (one per group of changed tokens), built by the upstream recipe
# ------------------------------------------------------------------------------------------
_PIECES: dict[Any, dict] = {}
_CONTEXTS: dict[Any, int] = {}


def _standard_names(present: set[str]) -> list[tuple[Any, set[str]]]:
    out = []
    for cls in STANDARD_ANNOTATIONS:
        if cls.n_body != 1:
            continue
        names = present.intersection((cls.full_name, *cls.aliases))
        if names:
            out.append((cls, names))
    return out


def _fill_standard(
    cols: dict[str, np.ndarray], owner: Any, std: list[tuple[Any, set[str]]]
) -> None:
    """Add the standard annotations some other array carries and ``cols`` lacks (the values upstream would generate)."""
    for cls, names in std:
        if names <= cols.keys():
            continue
        value = cls.annotation(owner, default="generate")
        for alias in names - {cls.full_name}:
            cols[alias] = value
        cols[cls.full_name] = np.asarray(value)


def _build_piece(
    mod: Any,
    key: Any,
    res_name: str,
    missing: frozenset[str],
    res_annots: dict[str, Any],
    input_cats: frozenset[str],
    input_all: frozenset[str],
) -> dict:
    """The template of ``res_name`` restricted to ``missing`` atoms with upstream's annotations (columns + bonds)."""
    template = mod.get_empty_ccd_template(
        ccd_code=res_name, hydrogen_policy="remove", **res_annots
    )
    template = template[np.isin(template.atom_name, list(missing))]
    if "is_token_center" in input_cats:
        mod.annotate_token_centers(template)
    if "occupancy" in input_all:
        template.set_annotation(
            "occupancy", np.ones(template.array_length(), dtype=float)
        )
    if "b_factor" in input_all:
        template.set_annotation(
            "b_factor", np.full(template.array_length(), np.nan, dtype=float)
        )
    existing = set(mod.get_annotation_categories(template, n_body="all"))
    to_default = (set(input_all) - existing) - {"atom_id", "coord_to_be_noised"}
    template = mod.default_annotations_and_conditions_from_registry(
        template, annotations=to_default
    )
    mod.SA_SRC.set_annotation(template, mod.SA_SRC.default_annotation(template))
    if getattr(template, "_system", None):
        message = "native copy: template pieces with system annotations"
        raise CopyNotSupported(message)
    cols = dict(template._annot)
    cols.pop("coord", None)
    _fill_standard(cols, template, _standard_names(set(input_cats) | set(cols)))
    return {
        "names": template.atom_name.tolist(),
        "cols": cols,
        "bonds": None if template.bonds is None else template.bonds.as_array(),
        "n": len(template),
    }


# ------------------------------------------------------------------------------------------
# the function
# ------------------------------------------------------------------------------------------
def make_copy_function(mod: Any) -> Any:
    """The replacement for ``mod.copy_generated_coordinates_to_input`` (``mod`` = the upstream module)."""
    upstream = mod.copy_generated_coordinates_to_input
    state: dict[str, Any] = {"excl": None, "reg": -1}

    def excluded() -> set[str]:
        if state["reg"] != len(mod.ANNOTATOR_REGISTRY):
            state["excl"] = (
                mod.DEFAULT_ATOM_LEVEL_ANNOTATIONS | set(mod.ANNOTATOR_REGISTRY.keys())
            ) - mod.ANNOTS_TO_KEEP
            state["reg"] = len(mod.ANNOTATOR_REGISTRY)
        return state["excl"]

    def copy_native(generated_atom_array: Any, input_atom_array: Any) -> Any:
        gen, inp = generated_atom_array, input_atom_array
        for arr in (gen, inp):
            if "token_id" not in arr._annot:
                mod.ensure_annotations(arr, "token_id")
        n_in = len(inp)
        in_tok = inp.token_id
        if n_in > 1 and (in_tok[1:] < in_tok[:-1]).any():
            message = "native copy: input token ids must be sorted"
            raise CopyNotSupported(message)

        coord, case, extra, missing = geom.copy_generated_coordinates(gen, inp)
        tokens, first, rank = np.unique(in_tok, return_index=True, return_inverse=True)
        rank = rank.reshape(-1)
        len(tokens)
        case3 = case == 3
        atom_case3 = case3[rank]

        # residue name of changed tokens = the generated token's
        g_tokens, g_first = np.unique(gen.token_id, return_index=True)
        res_name = inp.res_name
        if case3.any():
            res_name = res_name.copy()
            new_rn = gen.res_name[g_first][np.searchsorted(g_tokens, tokens)]
            res_name[atom_case3] = new_rn[rank[atom_case3]]

        if extra.any():
            crd = mod.C_CRD.mask(inp) | mod.C_CRDGRP.is_internal(inp)
            if np.any(extra & crd):
                message = "Predicted atom inventory omits coordinate-conditioned atoms; cannot preserve the input motif"
                raise ValueError(message)
        kept = np.flatnonzero(~extra)

        full_cols = dict(inp._annot)
        full_cols["res_name"] = res_name
        full_cols["original_global_index"] = np.arange(n_in)
        in_cols = {
            k: v[kept] for k, v in full_cols.items()
        }  # the input after the deletion of the extra atoms
        system = {
            k: np.array(v, copy=True) for k, v in getattr(inp, "_system", {}).items()
        }

        if not missing:
            cols = in_cols
            out = _new_array(
                AtomArrayPlus if isinstance(inp, AtomArrayPlus) else AtomArray,
                len(kept),
                coord[kept],
                cols,
                None if inp.bonds is None else inp.bonds[~extra],
                inp.box,
                system,
            )
            return _finish(mod, out)

        # ---- case-3 tokens that gain atoms ---------------------------------------------------------------
        m_tok = np.array([t for t, _ in missing], np.int64)
        m_rank = np.searchsorted(tokens, m_tok)
        T = len(m_rank)
        t_first = first[m_rank]  # first atom of each of those tokens
        excl = excluded()
        cand = [
            k
            for k, v in full_cols.items()
            if k not in excl and v.ndim == 1 and k != "original_global_index"
        ]
        # constant across the token?  (over all input atoms of the token, NaN == NaN)
        sel_atoms = np.isin(rank, m_rank)
        sub_rank = np.searchsorted(m_rank, rank[sel_atoms])  # m_rank is ascending
        const_names: list[str] = []
        partial_ok: dict[str, np.ndarray] = {}
        flags: dict[str, np.ndarray] = {}
        for k in cand:
            v = full_cols[k]
            fv = v[t_first]
            vs = v[sel_atoms]
            same = vs == fv[sub_rank]
            if v.dtype.kind == "f":
                same |= np.isnan(vs) & np.isnan(fv[sub_rank])
            ok = np.bincount(sub_rank[~same], minlength=T) == 0
            if ok.all():
                const_names.append(k)
            elif ok.any():
                partial_ok[k] = ok
            flags[k] = fv
        for k in ("res_name", "atom_name", "element"):
            if k in const_names:
                const_names.remove(k)
            partial_ok.pop(k, None)
        partial_names = tuple(partial_ok)
        # the full constant set also contains 'original_global_index' (-1 on new atoms)
        input_cats = frozenset(full_cols)
        input_all = frozenset(input_cats | set(system))

        # ---- groups -----------------------------------------------------------------------------------
        gen_names = gen.atom_name.tolist()
        gen_res_first = gen.res_name[g_first][np.searchsorted(g_tokens, m_tok)].tolist()
        sig_cols = [flags[k].tolist() for k in _CHAIN_FLAGS if k in flags]
        partial_cols = [partial_ok[k].tolist() for k in partial_names]
        ctx = _CONTEXTS.setdefault(
            (tuple(const_names), partial_names, input_cats, input_all), len(_CONTEXTS)
        )
        names_of = []
        group_of = np.empty(T, np.int64)
        groups: dict[Any, int] = {}
        group_list: list[dict] = []
        for i in range(T):
            idx = missing[i][1]
            nm = {gen_names[j]: int(j) for j in idx.tolist()}
            names_of.append(nm)
            p_sig = tuple(c[i] for c in partial_cols)
            key = (
                gen_res_first[i],
                frozenset(nm),
                tuple(c[i] for c in sig_cols),
                p_sig,
                ctx,
            )
            g = groups.get(key)
            if g is None:
                piece = _PIECES.get(key)
                if piece is None:
                    res_annots = {k: flags[k][i] for k in const_names}
                    for pk, is_const in zip(partial_names, p_sig, strict=True):
                        if is_const:
                            res_annots[pk] = flags[pk][i]
                    res_annots["original_global_index"] = np.full_like(0, -1, dtype=int)
                    piece = _PIECES[key] = _build_piece(
                        mod,
                        key,
                        gen_res_first[i],
                        frozenset(nm),
                        res_annots,
                        input_cats,
                        input_all,
                    )
                g = groups[key] = len(group_list)
                group_list.append(piece)
            group_of[i] = g
        piece_cols = set(group_list[0]["cols"].keys())
        for p in group_list[1:]:
            piece_cols &= p["cols"].keys()

        # ---- input and pieces share these columns (upstream: on_annotation_mismatch_policy='drop') ---------
        std_in = _standard_names(set(input_cats) | set(piece_cols))
        if any(
            not names <= in_cols.keys() for _, names in std_in
        ):  # defaults are computed on the array after the deletion
            owner = _new_array(
                AtomArrayPlus, len(kept), coord[kept], dict(in_cols), None, None, system
            )
            _fill_standard(in_cols, owner, std_in)
        names = [k for k in in_cols if k in piece_cols]

        # ---- block rows -------------------------------------------------------------------------------
        sizes = np.array([group_list[g]["n"] for g in group_of], np.int64)
        M = int(sizes.sum())
        row_tok = np.repeat(np.arange(T), sizes)
        row_start = np.cumsum(sizes) - sizes
        k_in_tok = np.arange(M) - row_start[row_tok]
        offsets = np.cumsum([0, *(p["n"] for p in group_list)])
        pool_row = offsets[group_of][row_tok] + k_in_tok
        gidx = []
        for i in range(T):
            nm, piece = names_of[i], group_list[group_of[i]]
            gidx.extend(nm[a] for a in piece["names"])
        block_coord = (
            gen.coord[np.array(gidx, np.int64)] if M else np.zeros((0, 3), np.float32)
        )

        cols_cat: dict[str, np.ndarray] = {}
        const_set = set(const_names)
        for k in names:
            if k == "original_global_index":
                block = np.full(M, -1, dtype=int)
            elif k in const_set:
                block = full_cols[k][t_first][row_tok]
            elif k in partial_ok:
                tpl = np.concatenate([p["cols"][k] for p in group_list])[pool_row]
                block = np.where(
                    partial_ok[k][row_tok], full_cols[k][t_first][row_tok], tpl
                )
            else:
                block = np.concatenate([p["cols"][k] for p in group_list])[pool_row]
            cols_cat[k] = np.concatenate([in_cols[k], block])

        # ---- insertion order, CCD order ------------------------------------------------------------------
        post_tok = in_tok[kept]
        ins_pos = np.searchsorted(post_tok, m_tok, side="right")[row_tok]
        slots = np.concatenate((2 * np.arange(len(kept)) + 1, 2 * ins_pos))
        order = np.argsort(slots, kind="stable")
        perm = standardize_permutation(
            *(
                cols_cat[k][order]
                for k in ("res_name", "atom_name", "chain_id", "res_id", "ins_code")
            )
        )
        take = order[perm]
        n_out = len(take)
        out_cols = {k: v[take] for k, v in cols_cat.items()}
        out_coord = np.concatenate(
            [coord[kept], block_coord.astype(np.float32, copy=False)]
        )[take]

        # ---- bonds: input bonds renumbered, template bonds, CCD bonds merged -------------------------------
        bonds = None
        if inp.bonds is not None or any(p["bonds"] is not None for p in group_list):
            base = inp.bonds[~extra] if inp.bonds is not None else BondList(len(kept))
            block_rows = []
            for i in range(T):
                b = group_list[group_of[i]]["bonds"]
                if b is not None and len(b):
                    c = b.copy()
                    c[:, :2] += row_start[i]
                    block_rows.append(c)
            whole = base + BondList(
                M, np.concatenate(block_rows) if block_rows else None
            )
            bonds = whole[order][perm]
            non_atomize = ~out_cols["atomize"]
            idx_map = np.flatnonzero(non_atomize)
            arr = connect_rows(
                *(
                    out_cols[k][idx_map]
                    for k in ("res_name", "atom_name", "chain_id", "res_id", "ins_code")
                )
            )
            arr[:, 0] = idx_map[arr[:, 0]]
            arr[:, 1] = idx_map[arr[:, 1]]
            bonds = bonds.merge(BondList(n_out, arr))

        out = _new_array(
            AtomArrayPlus, n_out, out_coord, out_cols, bonds, inp.box, system
        )
        return _finish(mod, out)

    def copy_generated_coordinates_to_input(
        generated_atom_array: Any, input_atom_array: Any
    ) -> Any:
        try:
            return copy_native(generated_atom_array, input_atom_array)
        except CopyNotSupported as why:
            # an input the one-pass form does not cover (e.g. an annotation that is residue-constant in some changed
            # tokens only: the loop gives those tokens different template columns): upstream's own loop, on the same
            # native structure core, answers for this call
            if not state.get("warned"):
                state["warned"] = True
                warnings.warn(
                    f"copy_generated_coordinates_to_input: {why}; this call runs upstream's token loop",
                    stacklevel=2,
                )
            return upstream(generated_atom_array, input_atom_array)

    copy_generated_coordinates_to_input.__wrapped__ = upstream  # type: ignore[attr-defined]
    return copy_generated_coordinates_to_input


def _new_array(
    cls: type,
    n: int,
    coord: np.ndarray,
    cols: dict[str, np.ndarray],
    bonds: Any,
    box: Any,
    system: dict,
) -> Any:
    out = cls(n)
    object.__setattr__(out, "coord", np.ascontiguousarray(coord, np.float32))
    out._annot.clear()
    out._annot.update(cols)
    object.__setattr__(out, "bonds", bonds)
    object.__setattr__(out, "box", None if box is None else box.copy())
    if system:
        out._system.update(system)
    return out


def _finish(mod: Any, out: Any) -> Any:
    """``_broadcast_src_component_residue_wise`` (vectorised) and the token-centre annotation."""
    sa = mod.SA_SRC
    src = sa.annotation(out)
    n = len(out)
    if n:
        starts = _residue_starts(out.chain_id, out.res_id, out.ins_code, out.res_name)
        res_of = np.cumsum(np.isin(np.arange(n), starts)) - 1
        nondot = src != "."
        if nondot.any():
            idx = np.flatnonzero(nondot)
            first_idx = np.full(len(starts), -1, np.int64)
            first_idx[res_of[idx[::-1]]] = idx[::-1]
            vals = src[first_idx[res_of[idx]]]
            if np.any(src[idx] != vals):
                message = "Found multiple non-trivial src_component values within a single residue."
                raise ValueError(message)
            res_val = np.full(len(starts), ".", dtype="<U10")
            has = first_idx >= 0
            res_val[has] = src[first_idx[has]]
        else:
            res_val = np.full(len(starts), ".", dtype="<U10")
        sa.set_annotation(out, res_val[res_of])
    if "is_token_center" in out._annot:
        mod.annotate_token_centers(out)
    return out


def install(mod: Any) -> None:
    """Replace ``copy_generated_coordinates_to_input`` of the upstream module."""
    mod.copy_generated_coordinates_to_input = make_copy_function(mod)
    warnings.filterwarnings(
        "ignore", message="Failed to generate annotation", module=__name__
    )
