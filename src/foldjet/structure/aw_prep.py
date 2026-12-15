"""Structure preparation: what ``atomworks.io.parser.parse`` / ``parse_atom_array`` do, on the native core.

Written from the behaviour RFD4 depends on (read from the call sites and the dumped inputs and results of real
calls), not from the atomworks code.  The path covers a polymer-only structure: label-id atoms from ``atom_site``,
chain info from ``entity`` / ``entity_poly`` / ``entity_poly_seq``, chemistry-completed atoms (missing atoms and
hydrogens from the component templates, atom order of the component), residue bonds from the component bond tables,
peptide / phosphodiester links with the leaving groups they displace, arginine naming, MSE -> MET, water and
crystallisation-aid removal, and the connectivity / entity ids.  What is not covered raises
``NotImplementedError`` with the reason (altloc choices, covalent struct_conn bonds, other link chemistry,
assemblies built from operators); nothing falls back to anything else.
"""

from __future__ import annotations

import bisect
import functools
import gzip
from pathlib import Path
from typing import Any

import numpy as np

from foldjet.structure import _aw_constants as K
from foldjet.structure.atomarray import AtomArray, BondList, BondType
from foldjet.structure.aw_ids import _components, add_id_and_entity_annotations

_H = frozenset(K.HYDROGEN_LIKE_SYMBOLS)
_ORDER = K.BIOTITE_BOND_TYPE_TO_BOND_ORDER
_BOND_ORDER_NUM = [_ORDER[n] for n in ("ANY", "SINGLE", "DOUBLE", "TRIPLE", "QUADRUPLE", "AROMATIC_SINGLE", "AROMATIC_DOUBLE", "AROMATIC_TRIPLE", "SINGLE", "COORDINATION")]
LINK_PRODUCT_CHARGES = {("B", 0, 4): -1, ("C", 1, 4): 0, ("N", 0, 4): 1, ("O", -1, 2): 0, ("O", 0, 1): -1, ("P", 0, 4): 1,
                        ("S", 0, 3): 1, ("SE", 0, 1): -1, ("SE", 0, 3): 1}  # formal-charge changes of a link product (ported table)


class AtomArrayStack:
    """Models of one structure: shared annotations and bonds, coordinates ``[M, N, 3]``."""

    def __init__(self, models: list[AtomArray]) -> None:
        self._base = models[0]
        self.coord = np.stack([m.coord for m in models])

    def stack_depth(self) -> int:
        return len(self.coord)

    def __len__(self) -> int:
        return len(self.coord)

    def array_length(self) -> int:
        return len(self._base)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        if name in ("_base", "coord"):
            raise AttributeError(name)
        return getattr(self._base, name)

    def get_annotation_categories(self) -> list[str]:
        return self._base.get_annotation_categories()

    def __getitem__(self, index: Any) -> Any:  # noqa: ANN401
        if isinstance(index, (int, np.integer)):
            out = self._base.copy()
            out.coord = self.coord[index].copy()
            return out
        raise NotImplementedError("AtomArrayStack supports integer model indexing only")


def _custom_missing(what: str) -> NotImplementedError:
    return NotImplementedError(f"native parse: {what} is not implemented (the input needs it; no fallback)")


# --------------------------------------------------------------------------- component templates
def _ccd():  # noqa: ANN202
    from foldjet.structure.aw_ccd import ccd_index  # noqa: PLC0415

    return ccd_index()


def _flag(a: np.ndarray) -> np.ndarray:
    return a == "Y"


@functools.lru_cache(maxsize=4096)
def _base_template(code: str) -> AtomArray | None:
    """The component with hydrogens, no coordinates, the annotations the preparation reads (``None``: not in the CCD)."""
    index = _ccd()
    if code not in index:
        return None
    block = index.block(code)
    if "chem_comp_atom" not in block:
        return None
    c = "chem_comp_atom"
    n = block.nrows(c)
    names = block.strings(c, "atom_id")
    t = AtomArray(n)
    t.set_annotation("res_id", np.ones(n, np.int64))
    t.set_annotation("res_name", np.full(n, code))
    t.set_annotation("atom_name", names)
    t.set_annotation("element", block.strings(c, "type_symbol"))
    t.set_annotation("charge", np.nan_to_num(block.floats(c, "charge"), nan=0.0).astype(np.int8))
    ctype = block.text("chem_comp", "type").strip().strip("'\"").upper() if "chem_comp" in block and block.has("chem_comp", "type") else "OTHER"
    t.set_annotation("chem_comp_type", np.full(n, ctype, dtype=f"<U{K.MAX_CHEM_TYPE_LENGTH}"))

    def col(item: str) -> np.ndarray:
        return block.strings(c, item) if block.has(c, item) else np.full(n, "", "U1")

    t.set_annotation("is_aromatic", _flag(col("pdbx_aromatic_flag")))
    t.set_annotation("is_leaving_atom", _flag(col("pdbx_leaving_atom_flag")))
    t.set_annotation("alt_atom_id", col("alt_atom_id"))
    t.set_annotation("stereo", col("pdbx_stereo_config"))
    t.set_annotation("is_backbone_atom", _flag(col("pdbx_backbone_atom_flag")))
    t.set_annotation("is_n_terminal_atom", _flag(col("pdbx_n_terminal_atom_flag")))
    t.set_annotation("is_c_terminal_atom", _flag(col("pdbx_c_terminal_atom_flag")))
    if "chem_comp_bond" in block:
        from foldjet.structure.aw_funcs import _BOND_ORDER  # noqa: PLC0415

        b = "chem_comp_bond"
        pos = {nm: i for i, nm in enumerate(names.tolist())}
        rows = [(pos[x], pos[y], _BOND_ORDER.get((o.upper(), f), 0)) for x, y, o, f in zip(
            block.strings(b, "atom_id_1"), block.strings(b, "atom_id_2"), block.strings(b, "value_order"),
            block.strings(b, "pdbx_aromatic_flag"), strict=True) if x in pos and y in pos]
        t.bonds = BondList(n, np.array(rows, np.int64).reshape(-1, 3))
    else:
        t.bonds = BondList(n)
    return t


def get_template(code: str, hydrogen_policy: str = "keep") -> AtomArray | None:
    t = _base_template(code)
    if t is None or hydrogen_policy == "keep":
        return t.copy() if t is not None else None
    t = t.copy()
    bonds = t.bonds.as_array()
    is_h = np.isin(t.element, tuple(_H))
    nhyd = np.zeros(len(t), np.int8)
    if len(bonds):
        a, b = bonds[:, 0], bonds[:, 1]
        np.add.at(nhyd, b[is_h[a] & ~is_h[b]], 1)
        np.add.at(nhyd, a[is_h[b] & ~is_h[a]], 1)
    t.set_annotation("nhyd", nhyd)
    return t[~is_h]


def _topology_leaving_groups(t: AtomArray) -> dict[str, tuple[tuple[str, ...], ...]]:
    flags = t.is_leaving_atom
    if not flags.any():
        return {}
    n = len(t)
    nbr: list[list[int]] = [[] for _ in range(n)]
    for a, b, _ in t.bonds.as_array().tolist():
        nbr[a].append(b)
        nbr[b].append(a)
    heavy = ~np.isin(t.element, tuple(_H))
    out: dict[str, list[list[int]]] = {}
    for centre in range(n):
        seen = {centre}
        for start in nbr[centre]:
            if start in seen:
                continue
            comp = [start]
            seen.add(start)
            k = 0
            while k < len(comp):
                for w in nbr[comp[k]]:
                    if w not in seen:
                        seen.add(w)
                        comp.append(w)
                k += 1
            h = [i for i in comp if heavy[i]]
            if all(flags[i] for i in (h if h else comp)):
                out.setdefault(str(t.atom_name[centre]), []).append(sorted(comp))
    return {p: tuple(tuple(str(t.atom_name[i]) for i in g) for g in sorted(gs, key=min)) for p, gs in out.items()}


@functools.lru_cache(maxsize=2048)
def leaving_groups(code: str) -> dict[str, tuple[tuple[str, ...], ...]]:
    if code in K.DO_NOT_MATCH_CCD:
        return {}
    t = _base_template(code)
    return {} if t is None else _topology_leaving_groups(t)


@functools.lru_cache(maxsize=2048)
def _atom_names(code: str) -> tuple[frozenset[str], frozenset[str], dict[str, str]] | None:
    t = _base_template(code)
    if t is None:
        return None
    std = frozenset(t.atom_name.tolist())
    alt = {a: s for a, s in zip(t.alt_atom_id.tolist(), t.atom_name.tolist(), strict=True) if a not in ("", "?", ".")}
    return std, frozenset(alt), alt


# --------------------------------------------------------------------------- sequence helpers
@functools.lru_cache(maxsize=4096)
def _comp_info(code: str) -> tuple[str | None, str | None]:
    """``(chem_comp type, one-letter code)`` of a component (``None``: not in the CCD)."""
    from foldjet.structure.aw_ccd import get_chem_comp_type  # noqa: PLC0415

    index = _ccd()
    if code in K.STANDARD_AA or code in K.STANDARD_DNA or code in K.STANDARD_RNA:
        ctype = get_chem_comp_type(code)
    elif code in index:
        ctype = get_chem_comp_type(code)
    else:
        return None, None
    one = None
    if code in index:
        block = index.block(code)
        if "chem_comp" in block and block.has("chem_comp", "one_letter_code"):
            one = block.text("chem_comp", "one_letter_code").strip()
    return ctype, one


def _one_letter(code: str, chain_type: Any, canonical: bool) -> str:  # noqa: ANN401
    from foldjet.structure.aw_providers import ChainType, ChainTypeInfo  # noqa: PLC0415

    if code == K.GAP:
        return K.GAP_ONE_LETTER
    ctype, one = _comp_info(code)
    ct = ChainType(int(chain_type))
    if ct in ChainTypeInfo.PROTEINS:
        if ctype in K.AA_LIKE_CHEM_TYPES and one and len(one) == 1 and one != "?":
            return one if (canonical or code in K.STANDARD_AA) else "X"
        return "X"
    if ct in ChainTypeInfo.NUCLEIC_ACIDS:
        if ctype in K.NA_LIKE_CHEM_TYPES and one and len(one) == 1 and one != "?":
            return one if (canonical or code in K.STANDARD_NA) else "N"
        return "N"
    return "X"


def _sequences(res_names: list[str], chain_type: Any) -> tuple[str, str]:  # noqa: ANN401
    from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

    if ChainType(int(chain_type)).is_polymer():
        return ("".join(_one_letter(r, chain_type, False) for r in res_names), "".join(_one_letter(r, chain_type, True) for r in res_names))
    return "X" * len(res_names), "X" * len(res_names)


def _update_sequences(info: dict) -> None:
    info["processed_entity_non_canonical_sequence"], info["processed_entity_canonical_sequence"] = _sequences(info["res_name"], info["chain_type"])


def _infer_chain_type(seq: list[str]) -> Any:  # noqa: ANN401
    from foldjet.structure.aw_ccd import get_chem_comp_type  # noqa: PLC0415
    from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

    n = dict.fromkeys(("aa", "D", "L", "dna", "rna", "non"), 0)
    for name in seq:
        try:
            t = get_chem_comp_type(name)
        except KeyError:
            t = "OTHER"
        if t in K.AA_LIKE_CHEM_TYPES:
            n["aa"] += 1
            n["D"] += t in K.POLYPEPTIDE_D_CHEM_TYPES
            n["L"] += t in K.POLYPEPTIDE_L_CHEM_TYPES
        elif t in K.RNA_LIKE_CHEM_TYPES:
            n["rna"] += 1
        elif t in K.DNA_LIKE_CHEM_TYPES:
            n["dna"] += 1
        else:
            n["non"] += 1
    if n["rna"] and n["dna"]:
        return ChainType.DNA_RNA_HYBRID
    if n["L"] or n["D"]:
        return ChainType.POLYPEPTIDE_L if n["L"] >= n["D"] else ChainType.POLYPEPTIDE_D
    if n["aa"]:
        return ChainType.POLYPEPTIDE_L
    if n["rna"]:
        return ChainType.RNA
    if n["dna"]:
        return ChainType.DNA
    if n["non"]:
        return ChainType.NON_POLYMER
    message = f"Could not infer chain type from residue names: {seq}"
    raise ValueError(message)


def build_chain_info(atoms: AtomArray, entity: dict | None = None, entity_poly: dict | None = None, entity_poly_seq: dict | None = None) -> dict:
    from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

    cats = atoms.get_annotation_categories()
    if "transformation_id" in cats:
        atoms = atoms[atoms.transformation_id == atoms.transformation_id[0]]
    starts = atoms.get_residue_starts()
    chains = atoms.chain_id[starts]
    info: dict[str, dict] = {}
    for chain in dict.fromkeys(chains.tolist()):
        sel = chains == chain
        seq = atoms.res_name[starts][sel].tolist()
        if "chain_type" in cats:
            ct = ChainType(int(atoms.chain_type[atoms.chain_id == chain][0]))
        elif np.all(atoms.hetero[starts][sel]):
            ct = ChainType.NON_POLYMER
        else:
            ct = _infer_chain_type(seq)
        info[chain] = {"chain_type": ct, "is_polymer": ct.is_polymer(), "res_id": atoms.res_id[starts][sel].tolist(), "res_name": seq}
        if "label_entity_id" in cats:
            info[chain]["label_entity"] = str(atoms.label_entity_id[atoms.chain_id == chain][0])
    if entity is not None or entity_poly is not None:
        if not any("label_entity" in v for v in info.values()):
            message = "Entity data provided (entity/entity_poly) but no chains have label_entity field."
            raise ValueError(message)
        ent = {str(e): {k: str(v[i]) for k, v in entity.items()} for i, e in enumerate(entity["id"])} if entity and "id" in entity else {}
        poly = {str(e): {k: str(v[i]) for k, v in entity_poly.items()} for i, e in enumerate(entity_poly["entity_id"])} if entity_poly and "entity_id" in entity_poly else {}
        for chain, v in info.items():
            eid = v.get("label_entity")
            if not eid:
                continue
            ed, pd = ent.get(eid, {}), poly.get(eid, {})
            ec = ed.get("pdbx_ec", "?")
            v["ec_numbers"] = [x.strip() for x in ec.split(",")] if ec and ec != "?" else []
            if "pdbx_seq_one_letter_code_can" in pd:
                v["unprocessed_entity_canonical_sequence"] = pd["pdbx_seq_one_letter_code_can"].replace("\n", "")
            if "pdbx_seq_one_letter_code" in pd:
                v["unprocessed_entity_non_canonical_sequence"] = pd["pdbx_seq_one_letter_code"].replace("\n", "")
            if "type" in pd:
                ct = _chain_type_from_name(pd["type"])
                v["chain_type"], v["is_polymer"] = ct, ct.is_polymer()
            elif "type" in ed:
                et = ed["type"].strip().lower()
                if et == "polymer":
                    inferred = v["chain_type"]
                    if not inferred.is_polymer():
                        inferred = _infer_chain_type(v["res_name"])
                    ct = inferred if inferred.is_polymer() else ChainType.OTHER_POLYMER
                else:
                    ct = _chain_type_from_name(et)
                v["chain_type"], v["is_polymer"] = ct, ct.is_polymer()
    if entity_poly_seq is not None:
        for chain, v in info.items():
            eid = v.get("label_entity")
            if not eid:
                continue
            m = entity_poly_seq["entity_id"].astype(str) == str(eid)
            if not m.any():
                continue
            v["has_sequence_heterogeneity"] = bool(np.any(entity_poly_seq["hetero"][m].astype(str) == "y")) if "hetero" in entity_poly_seq else False
            ids, names = entity_poly_seq["num"][m].astype(int), entity_poly_seq["mon_id"][m]
            have = np.array(v["res_id"]).astype(int)
            miss = ~np.isin(ids, have)
            if miss.any():
                if len(set(ids[miss].tolist())) != int(miss.sum()):
                    message = f"Chain {chain}: Duplicate res_ids found in missing residues from entity_poly_seq."
                    raise AssertionError(message)
                all_ids = np.concatenate([have, ids[miss]])
                all_names = np.concatenate([np.array(v["res_name"]), names[miss]])
                o = np.argsort(all_ids)
                v["res_id"], v["res_name"] = all_ids[o].tolist(), all_names[o].tolist()
    for v in info.values():
        _update_sequences(v)
    present = set(np.unique(atoms.chain_id).tolist())
    return {k: v for k, v in info.items() if k in present and "res_name" in v}


def _chain_type_from_name(name: str) -> Any:  # noqa: ANN401
    from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

    return ChainType.as_enum(_MMCIF_TYPES.get(name.strip().lower(), name))


_MMCIF_TYPES = {"polypeptide(l)": "POLYPEPTIDE_L", "polypeptide(d)": "POLYPEPTIDE_D", "polydeoxyribonucleotide": "DNA",
                "polyribonucleotide": "RNA", "polydeoxyribonucleotide/polyribonucleotide hybrid": "DNA_RNA_HYBRID",
                "cyclic-pseudo-peptide": "CYCLIC_PSEUDO_PEPTIDE", "peptide nucleic acid": "PEPTIDE_NUCLEIC_ACID", "other": "OTHER_POLYMER",
                "non-polymer": "NON_POLYMER", "branched": "BRANCHED", "macrolide": "MACROLIDE", "water": "WATER"}


# --------------------------------------------------------------------------- atom-level steps
def _keep(atoms: AtomArray, keep: np.ndarray) -> AtomArray:
    return atoms if keep.all() else atoms[keep]


def remove_components(atoms: AtomArray, remove_waters: bool = True, remove_ccds: tuple = ()) -> AtomArray:  # noqa: FBT001, FBT002
    if not remove_ccds and not remove_waters:
        return atoms
    drop = {c.upper() for c in remove_ccds} | (set(K.WATER_LIKE_CCDS) if remove_waters else set())
    keep = ~np.isin(atoms.res_name, list(drop))
    if remove_ccds and keep.any() and not keep.all() and atoms.bonds is not None:
        starts = atoms.get_residue_starts(add_exclusive_stop=True)
        res_of = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
        keep_res = keep[starts[:-1]]
        bonds = atoms.bonds.as_array()
        pairs = bonds[bonds[:, 2] != BondType.COORDINATION][:, :2]
        for comp in _components(len(keep_res), res_of[pairs]):
            keep_res[comp] = keep_res[comp].any()
        keep = keep_res[res_of]
        if remove_waters:
            keep &= ~np.isin(atoms.res_name, K.WATER_LIKE_CCDS)
    return _keep(atoms, keep)


def mse_to_met(atoms: AtomArray, chain_info: dict | None = None) -> AtomArray:
    from foldjet.structure.aw_funcs import standardize_order  # noqa: PLC0415

    mse = atoms.res_name == "MSE"
    if mse.any():
        se = (atoms.atom_name == "SE") & mse
        atoms.res_name[mse] = "MET"
        atoms.hetero[mse] = False
        atoms.atom_name[se] = "SD"
        atoms.element[se] = "S"
        idx = np.flatnonzero(mse)
        full = np.arange(len(atoms))
        full[idx] = idx[standardize_order(atoms[mse])]
        atoms = atoms[full]
    for v in (chain_info or {}).values():
        if "MSE" in v.get("res_name", []):
            v["res_name"] = ["MET" if r == "MSE" else r for r in v["res_name"]]
            _update_sequences(v)
    return atoms


def resolve_arginine_naming(atoms: AtomArray) -> AtomArray:
    arg = atoms.res_name == "ARG"
    m1, m2, cd = ((atoms.atom_name == n) & arg for n in ("NH1", "NH2", "CD"))
    d1 = np.linalg.norm(atoms.coord[cd] - atoms.coord[m1], axis=-1)
    d2 = np.linalg.norm(atoms.coord[cd] - atoms.coord[m2], axis=-1)
    swap_local = (d1 > d2) & np.isfinite(d1) & np.isfinite(d2)
    if swap_local.any():
        swap = np.zeros(len(atoms), bool)
        swap[m1] = swap_local
        swap[m2] = swap_local
        a, b = atoms.coord[m1 & swap].copy(), atoms.coord[m2 & swap].copy()
        atoms.coord[m1 & swap], atoms.coord[m2 & swap] = b, a
    return atoms


def standardize_atom_names(atoms: AtomArray) -> AtomArray:
    """Component atom names (alternative ids mapped, unknown hydrogens dropped, unknown heavy atoms raise)."""
    keep = np.ones(len(atoms), bool)
    starts = atoms.get_residue_starts(add_exclusive_stop=True)
    for s, e in zip(starts[:-1].tolist(), starts[1:].tolist(), strict=True):
        code = str(atoms.res_name[s])
        if code in K.DO_NOT_MATCH_CCD:
            continue
        info = _atom_names(code)
        if info is None or not info[0]:
            continue
        std, alt, alt_to_std = info
        names = atoms.atom_name[s:e]
        if std.issuperset(names.tolist()):
            continue
        n_std = sum(1 for x in names if x in std)
        n_alt = sum(1 for x in names if x in alt)
        by_alt = bool(alt) and n_alt > n_std
        for j, nm in enumerate(names.tolist()):
            if by_alt:
                if nm in alt and nm in alt_to_std:
                    atoms.atom_name[s + j] = alt_to_std[nm]
                    continue
                if nm in std:
                    continue
            elif nm in std:
                continue
            elif nm in alt_to_std:
                atoms.atom_name[s + j] = alt_to_std[nm]
                continue
            if atoms.element[s + j] in _H:
                keep[s + j] = False
            else:
                message = (f"Atom '{nm}' in residue {code} (chain {atoms.chain_id[s]}, res_id {atoms.res_id[s]}) matches neither "
                           "standard nor alternative CCD names. If this is a custom component, provide its chem_comp_atom and chem_comp_bond definitions.")
                raise ValueError(message)
    return _keep(atoms, keep)


def _common_concat(parts: list[AtomArray]) -> AtomArray:
    """Concatenation keeping the annotations every part has (biotite's rule for differing sets)."""
    from foldjet.structure.atomarray import concatenate  # noqa: PLC0415

    common = [n for n in parts[0].get_annotation_categories() if all(n in p.get_annotation_categories() for p in parts[1:])]
    trimmed = []
    for p in parts:
        q = p.copy() if len(p.get_annotation_categories()) != len(common) else p
        for n in set(q.get_annotation_categories()) - set(common):
            q.del_annotation(n)
        trimmed.append(q)
    return concatenate(trimmed)


def add_missing_atoms(atoms: AtomArray, chain_info: dict, hydrogen_policy: str = "keep") -> AtomArray:
    from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

    cats = atoms.get_annotation_categories()
    if "charge" not in cats:
        message = "Input atom_array is missing 'charge' annotation."
        raise ValueError(message)
    if "transformation_id" in cats and "chain_iid" not in cats:
        message = "Structure has transformation_id but no chain_iid annotation."
        raise ValueError(message)
    key = "chain_iid" if "chain_iid" in cats else "chain_id"
    ids = atoms.get_annotation(key)
    first = np.unique(ids, return_index=True)[1]
    pieces: list[AtomArray] = []
    positions: list[int] = []
    for ident in ids[np.sort(first)]:
        mask = ids == ident
        idx = np.flatnonzero(mask)
        chain = str(atoms.chain_id[idx[0]])
        if chain not in chain_info:
            message = f"Chain ID {chain} (from chain_identifier {ident}) not found in chain_info_dict!"
            raise AssertionError(message)
        ci = chain_info[chain]
        seq, res_ids = ci["res_name"], ci["res_id"]
        chain_type = ChainType.as_enum(ci["chain_type"])
        sub = atoms[idx]
        rs = sub.get_residue_starts(add_exclusive_stop=True)
        keys: dict[tuple[int, int], tuple[int, int]] = {}
        seen: dict[int, int] = {}
        for s, e in zip(rs[:-1].tolist(), rs[1:].tolist(), strict=True):
            r = int(sub.res_id[s])
            keys[(r, seen.get(r, 0))] = (s, e)
            seen[r] = seen.get(r, 0) + 1
        sorted_keys = sorted(keys)
        rank = {k: i for i, k in enumerate(sorted_keys)}
        level = {n: sub.get_annotation(n)[0] for n in (*K.CHAIN_LEVEL_ANNOTATIONS, *K.PN_UNIT_LEVEL_ANNOTATIONS, *K.MOLECULE_LEVEL_ANNOTATIONS,
                                                       *K.TRANSFORMATION_LEVEL_ANNOTATIONS) if n in cats}
        level["chain_type"], level["is_polymer"] = np.int8(chain_type), chain_type.is_polymer()
        seen_res: dict[int, int] = {}
        for k, (code, rid) in enumerate(zip(seq, res_ids, strict=True)):
            rid = int(rid)
            rk = (rid, seen_res.get(rid, 0))
            seen_res[rid] = rk[1] + 1
            if rk not in keys:
                t = get_template(code, hydrogen_policy)
                if t is None:
                    message = f"Cannot add completely missing residue {code} (res_id={rid}, chain={chain}): no CCD template available."
                    raise ValueError(message)
                piece = t
                for n, v in {**level, "res_id": rid, "occupancy": 0.0, "b_factor": np.nan, "label_alt_id": "."}.items():
                    piece.set_annotation(n, np.full(len(piece), v))
                piece.set_annotation("label_alt_id", np.full(len(piece), ".", dtype=sub.label_alt_id.dtype)) if "label_alt_id" in cats else None
            else:
                s, e = keys[rk]
                if str(sub.res_name[s]) != code:
                    message = f"Mismatch: residue ID {rid} in chain {chain} has name {sub.res_name[s]} instead of {code}"
                    raise AssertionError(message)
                t = get_template(code, hydrogen_policy)
                if t is None:
                    continue
                have = set(sub.atom_name[s:e].tolist())
                if not have <= set(t.atom_name.tolist()):
                    continue
                miss = ~np.isin(t.atom_name, list(have))
                if not miss.any():
                    continue
                piece = t[miss]
                for n, v in level.items():
                    piece.set_annotation(n, np.full(len(piece), v))
                piece.set_annotation("occupancy", np.zeros(len(piece)))
                piece.set_annotation("b_factor", np.full(len(piece), np.nan))
                for n in K.RESIDUE_LEVEL_ANNOTATIONS:
                    if n in cats:
                        piece.set_annotation(n, np.full(len(piece), sub.get_annotation(n)[s]))
            nxt = rank.get(rk)
            nxt = (nxt + 1) if nxt is not None else bisect.bisect_left(sorted_keys, rk)
            if nxt >= len(sorted_keys):
                pos = int(idx[-1]) + 1
            else:
                pos = int(idx[keys[sorted_keys[nxt]][0]])
            pieces.append(piece)
            positions.append(pos)
    if not pieces:
        return atoms
    from foldjet.structure.aw_funcs import _insert_common  # noqa: PLC0415

    return _insert_common(atoms, pieces, positions)


def _bond_degree(atoms: AtomArray) -> np.ndarray:
    deg = np.zeros(len(atoms))
    b = atoms.bonds.as_array()
    if len(b):
        w = np.array(_BOND_ORDER_NUM)[b[:, 2]]
        np.add.at(deg, b[:, 0], w)
        np.add.at(deg, b[:, 1], w)
    return deg


def _residue_of(atoms: AtomArray) -> np.ndarray:
    starts = atoms.get_residue_starts(add_exclusive_stop=True)
    return np.repeat(np.arange(len(starts) - 1), np.diff(starts))


def _inter_bonds(atoms: AtomArray) -> np.ndarray:
    b = atoms.bonds.as_array()
    b = b[b[:, 2] != BondType.COORDINATION]
    ident = ["chain_id", "res_id", "ins_code"] + (["transformation_id"] if "transformation_id" in atoms.get_annotation_categories() else [])
    inter = np.zeros(len(b), bool)
    for f in ident:
        v = atoms.get_annotation(f)
        inter |= v[b[:, 0]] != v[b[:, 1]]
    return b[inter]


def infer_bonds_from_residue_names(atoms: AtomArray, custom: dict | None, sanitize: bool) -> AtomArray:  # noqa: FBT001
    """Residue bonds (component tables, file overrides), polymer links, and - when ``sanitize`` - the link chemistry."""
    from foldjet.structure.aw_funcs import connect_via_residue_names  # noqa: PLC0415

    if "charge" not in atoms.get_annotation_categories():
        message = "Bond inference requires a 'charge' annotation."
        raise AssertionError(message)
    if len(atoms) == 0:
        return atoms
    starts = atoms.get_residue_starts(add_exclusive_stop=True)
    rows = []
    for s, e in zip(starts[:-1].tolist(), starts[1:].tolist(), strict=True):
        res = atoms[s:e]
        res.bonds = None
        b = connect_via_residue_names(res, inter_residue=False, custom_bond_dict=None).as_array()
        if custom and str(atoms.res_name[s]) in custom:
            ov = custom[str(atoms.res_name[s])]
            names = {n: i for i, n in enumerate(res.atom_name.tolist())}
            extra = [(names[x], names[y], t) for (x, y), t in ov.items() if x in names and y in names]
            if extra:
                from foldjet.structure.atomarray import BondList as BL  # noqa: PLC0415

                b = BL(len(res), b).merge(BL(len(res), np.array(extra, np.int64))).as_array()
        b = b.copy()
        b[:, :2] += s
        rows.append(b)
    new = BondList(len(atoms), np.concatenate(rows)) if rows else BondList(len(atoms))
    atoms.bonds = new if atoms.bonds is None else atoms.bonds.merge(new)
    atoms = _add_polymer_bonds(atoms)
    return _resolve_link_chemistry(atoms) if sanitize else atoms


def _add_polymer_bonds(atoms: AtomArray) -> AtomArray:
    from foldjet.structure.aw_funcs import get_polymerization_atoms  # noqa: PLC0415
    from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

    if atoms.bonds is None or "chain_type" not in atoms.get_annotation_categories():
        return atoms
    tid = atoms.transformation_id if "transformation_id" in atoms.get_annotation_categories() else None
    rs = atoms.get_residue_starts(add_exclusive_stop=True)
    names = atoms.atom_name.tolist()
    res_of = _residue_of(atoms)
    new = []
    cache: dict[Any, Any] = {}

    def sites(code: str, ct: int) -> Any:  # noqa: ANN401
        if (code, ct) not in cache:
            cache[code, ct] = get_polymerization_atoms(code, ChainType.as_enum(ct))
        return cache[code, ct]

    def find(s: int, e: int, nm: str) -> int | None:
        try:
            return names.index(nm, s, e)
        except ValueError:
            return None

    for i in range(len(rs) - 2):
        s1, e1, s2, e2 = int(rs[i]), int(rs[i + 1]), int(rs[i + 1]), int(rs[i + 2])
        if atoms.chain_id[s1] != atoms.chain_id[s2] or (tid is not None and tid[s1] != tid[s2]):
            continue
        if int(atoms.res_id[s2]) - int(atoms.res_id[s1]) > 1:
            continue
        a1, a2 = sites(str(atoms.res_name[s1]), int(atoms.chain_type[s1])), sites(str(atoms.res_name[s2]), int(atoms.chain_type[s2]))
        if a1[0] is None or a2[1] is None:
            continue
        idx_in, idx_out = find(s2, e2, a2[1]), find(s1, e1, a1[0])
        if idx_in is None or idx_out is None:
            continue
        existing = False
        for atom, other in ((idx_out, idx_in), (idx_in, idx_out)):
            nb, ty = atoms.bonds.get_bonds(atom)
            if res_of[other] in res_of[nb[ty != BondType.COORDINATION]]:
                existing = True
        if existing:
            continue
        rev_in = find(s1, e1, a1[1]) if a1[1] is not None else None
        rev_out = find(s2, e2, a2[0]) if a2[0] is not None else None
        if rev_in is not None and rev_out is not None:
            nb, ty = atoms.bonds.get_bonds(rev_in)
            if np.any((nb == rev_out) & (ty != BondType.COORDINATION)):
                continue
        new.append((idx_out, idx_in, int(BondType.SINGLE)))
    if new:
        atoms.bonds = atoms.bonds.merge(BondList(len(atoms), np.array(new, np.int64)))
    return atoms


def _resolve_link_chemistry(atoms: AtomArray) -> AtomArray:
    """Remove the leaving groups of the polymer links and fix the charges; other link chemistry is not native."""
    from foldjet.structure.aw_funcs import get_polymerization_atoms  # noqa: PLC0415
    from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

    inter = _inter_bonds(atoms)
    if not len(inter):
        return atoms
    cats = atoms.get_annotation_categories()
    names = atoms.atom_name
    for a, b, t in inter.tolist():
        site = [get_polymerization_atoms(str(atoms.res_name[x]), ChainType.as_enum(int(atoms.chain_type[x])) if "chain_type" in cats else None) for x in (a, b)]
        if t != BondType.SINGLE or (names[a], names[b]) not in ((site[0][0], site[1][1]), (site[0][1], site[1][0])):
            raise _custom_missing(f"link chemistry of a non-polymer bond ({atoms.res_name[a]}/{names[a]} - {atoms.res_name[b]}/{names[b]})")
    has_nhyd = "nhyd" in cats
    if has_nhyd:
        raise _custom_missing("link chemistry with implicit hydrogens (hydrogen_policy='remove')")
    ends = np.unique(inter[:, :2])
    linked = np.zeros(len(atoms), bool)
    linked[ends] = True
    budget_in = np.bincount(inter[:, :2].ravel(), minlength=len(atoms))  # single bonds: one order each
    rs = atoms.get_residue_starts(add_exclusive_stop=True)
    sizes = np.diff(rs)
    r_start, r_stop = np.repeat(rs[:-1], sizes), np.repeat(rs[1:], sizes)
    preserved_all = np.isfinite(atoms.coord).all(axis=-1)
    leaving = np.zeros(len(atoms), bool)
    cur = -1
    for ai in ends.tolist():
        groups = leaving_groups(str(atoms.res_name[ai])).get(str(atoms.atom_name[ai]), ())
        if not groups:
            continue
        s, e = int(r_start[ai]), int(r_stop[ai])
        if s != cur:
            rnames = atoms.atom_name[s:e]
            present = set(rnames.tolist())
            cur = s
            link_names = set(rnames[linked[s:e]].tolist())
        attached = [g for g in groups if not present.isdisjoint(g)]
        removable = [g for g in attached if linked_ok(g, link_names)]
        budget = max(0, int(budget_in[ai]) - (len(groups) - len(attached)))
        for g in removable[:budget]:
            leaving[s:e] |= np.isin(rnames, list(g))
    _ = preserved_all  # polymer links displace their leaving groups whether or not the atoms were observed
    if leaving.any():
        lb = atoms.bonds.as_array()
        for a, b, _t in lb.tolist():
            if leaving[a] != leaving[b] and not (linked[a] or linked[b]):
                raise ValueError("A leaving atom bonds to an atom that is not the linking parent")
        atoms = atoms[~leaving]
    # charges of the link products (atoms with the changed valence)
    impacted = np.zeros(len(atoms), bool)
    inter = _inter_bonds(atoms)
    impacted[np.unique(inter[:, :2])] = True
    if np.isin(atoms.element, tuple(_H)).any():
        deg = _bond_degree(atoms)
        for i in np.flatnonzero(impacted).tolist():
            key = (str(atoms.element[i]).upper(), int(atoms.charge[i]), int(deg[i]))
            if key in LINK_PRODUCT_CHARGES:
                atoms.charge[i] = LINK_PRODUCT_CHARGES[key]
            elif key == ("O", 0, 3):
                raise _custom_missing("oxygen link product")
        if np.any((atoms.element == "N") & (atoms.charge == 1) & impacted):
            raise _custom_missing("amide normalisation of a charged linked nitrogen")
    return atoms


def linked_ok(group: tuple[str, ...], linked_names: set[str]) -> bool:
    return linked_names.isdisjoint(group)


# --------------------------------------------------------------------------- annotations from the component
def add_annotations_from_ccd(atoms: AtomArray) -> AtomArray:
    """Fill ``charge`` / ``stereo`` / ``is_aromatic`` / ``is_leaving_atom`` / backbone / terminal flags where missing."""
    n = len(atoms)
    annots = ("charge", "stereo", "is_aromatic", "is_leaving_atom", "is_backbone_atom", "is_n_terminal_atom", "is_c_terminal_atom")
    have = set(atoms.get_annotation_categories())
    cols: dict[str, np.ndarray] = {a: atoms.get_annotation(a) for a in annots if a in have}
    starts = atoms.get_residue_starts(add_exclusive_stop=True)
    layouts: dict[Any, Any] = {}
    for s, e in zip(starts[:-1].tolist(), starts[1:].tolist(), strict=True):
        code = str(atoms.res_name[s])
        if code in K.DO_NOT_MATCH_CCD:
            continue
        t = _base_template(code)
        if t is None:
            continue
        rn = atoms.atom_name[s:e]
        key = (code, tuple(rn.tolist()))
        if key not in layouts:
            _, ti, ri = np.intersect1d(t.atom_name, rn, assume_unique=True, return_indices=True)
            layouts[key] = (ri, [(a, t.get_annotation(a)[ti]) for a in annots if a in t.get_annotation_categories()])
        ri, vals = layouts[key]
        gi = s + ri
        for a, tv in vals:
            if a not in cols:
                if a == "stereo":
                    cols[a] = np.full(n, "", "U1")
                elif a.startswith("is_"):
                    cols[a] = np.zeros(n, bool)
                else:
                    cols[a] = np.zeros(n, np.int8)
            cur = cols[a][gi]
            if a == "charge":
                miss = cur == 0
            elif a == "stereo":
                miss = np.isin(cur, ("", ".", "?"))
            else:
                miss = ~cur
            col = cols[a]
            if col.dtype.kind == "U" and tv.dtype.itemsize > col.dtype.itemsize:
                col = cols[a] = col.astype(tv.dtype)
            col[gi[miss]] = tv[miss]
    for a, v in cols.items():
        atoms.set_annotation(a, v)
    return atoms


# --------------------------------------------------------------------------- reading
def _read_bytes(path: Path) -> bytes:
    name = str(path)
    raw = path.read_bytes()
    if name.endswith(".zst"):
        import zstandard  # noqa: PLC0415

        return zstandard.ZstdDecompressor().decompressobj().decompress(raw)
    if name.endswith((".gz", ".gzip")):
        return gzip.decompress(raw)
    return raw


def _category(block: Any, name: str) -> dict[str, np.ndarray] | None:  # noqa: ANN401
    if name not in block:
        return None
    out = {}
    for item in block.items(name):
        out[item] = block.strings(name, item)
    return out


def _chem_comp_bond_overrides(block: Any) -> dict | None:  # noqa: ANN401
    if "chem_comp_bond" not in block:
        return None
    from foldjet.structure.aw_funcs import _BOND_ORDER  # noqa: PLC0415

    out: dict[str, dict] = {}
    c = "chem_comp_bond"
    for code, a, b, o, f in zip(block.strings(c, "comp_id"), block.strings(c, "atom_id_1"), block.strings(c, "atom_id_2"),
                                block.strings(c, "value_order"), block.strings(c, "pdbx_aromatic_flag"), strict=True):
        out.setdefault(code, {})[tuple(sorted((a, b)))] = _BOND_ORDER.get((o.upper(), f), 0)
    return out


def _atoms_from_atom_site(block: Any, model: int | None) -> tuple[AtomArray, list[int]]:  # noqa: ANN401
    c = "atom_site"
    if c not in block:
        message = "no atom_site category"
        raise ValueError(message)
    n = block.nrows(c)
    models = block.ints(c, "pdbx_PDB_model_num", null=1) if block.has(c, "pdbx_PDB_model_num") else np.ones(n, np.int32)
    model_ids = list(dict.fromkeys(models.tolist()))
    sel = np.ones(n, bool) if model is None else models == model_ids[model - 1 if model > 0 else model]
    if model is None and len(model_ids) > 1:
        raise _custom_missing("a multi-model file")
    if block.has(c, "label_alt_id"):
        alt = block.strings(c, "label_alt_id")
        if np.any(~np.isin(alt, (".", "?", ""))):
            raise _custom_missing("alternate locations (label_alt_id) - the altloc choice")
    else:
        alt = np.full(n, ".", "U1")
    a = AtomArray(int(sel.sum()))
    a.coord = np.stack([block.floats(c, f"Cartn_{x}") for x in "xyz"], axis=1)[sel].astype(np.float32)
    a.set_annotation("chain_id", block.strings(c, "label_asym_id")[sel])
    a.set_annotation("res_id", block.ints(c, "label_seq_id", null=-1)[sel].astype(np.int64))
    a.set_annotation("res_name", block.strings(c, "label_comp_id")[sel])
    a.set_annotation("hetero", (block.strings(c, "group_PDB") == "HETATM")[sel])
    a.set_annotation("atom_name", block.strings(c, "label_atom_id")[sel])
    a.set_annotation("element", block.strings(c, "type_symbol")[sel])
    a.set_annotation("ins_code", np.full(len(a), "", "U1"))
    a.set_annotation("label_alt_id", alt[sel])
    for dst, item, null in (("label_entity_id", "label_entity_id", -1),):
        if block.has(c, item):
            a.set_annotation(dst, block.ints(c, item, null=null)[sel].astype(np.int16))
    if block.has(c, "auth_seq_id"):
        a.set_annotation("auth_seq_id", block.ints(c, "auth_seq_id", null=-1)[sel].astype(np.int64))
    a.set_annotation("b_factor", np.nan_to_num(block.floats(c, "B_iso_or_equiv"), nan=np.nan)[sel] if block.has(c, "B_iso_or_equiv") else np.zeros(len(a)))
    if block.has(c, "occupancy"):
        a.set_annotation("occupancy", block.floats(c, "occupancy")[sel])
    ch = np.nan_to_num(block.floats(c, "pdbx_formal_charge"), nan=0.0) if block.has(c, "pdbx_formal_charge") else np.zeros(n)
    a.set_annotation("charge", ch[sel].astype(np.int8))
    if block.has(c, "transformation_id"):
        a.set_annotation("transformation_id", block.strings(c, "transformation_id")[sel])
    box = None
    if "cell" in block and all(block.has("cell", f"length_{x}") for x in "abc"):
        la, lb, lc = (float(block.floats("cell", f"length_{x}")[0]) for x in "abc")
        angles = [float(block.floats("cell", f"angle_{x}")[0]) for x in ("alpha", "beta", "gamma")]
        box = _box_vectors(la, lb, lc, *angles)
    a.box = box
    return a, model_ids


# --------------------------------------------------------------------------- pipeline
def _prepare(atoms: AtomArray, block: Any, cfg: Any) -> tuple[AtomArray, dict]:  # noqa: ANN401, C901, PLR0912, PLR0915
    from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

    cats = atoms.get_annotation_categories()
    if atoms.bonds is None:
        atoms.bonds = BondList(len(atoms))
    if "label_entity_id" not in cats:
        if "chain_entity" in cats:
            atoms.set_annotation("label_entity_id", atoms.chain_entity.astype(np.int16))
        else:
            _, inv = np.unique(atoms.chain_id, return_inverse=True)  # one entity id per chain, in order of first appearance
            first = np.unique(atoms.chain_id, return_index=True)[1]
            atoms.set_annotation("label_entity_id", np.argsort(np.argsort(first))[inv].astype(np.int16))
    if "occupancy" not in cats:
        atoms.set_annotation("occupancy", np.ones(len(atoms)))
    if "transformation_id" in atoms.get_annotation_categories():
        atoms.set_annotation("transformation_id", atoms.transformation_id.astype(str))
    atoms = remove_components(atoms, remove_waters=cfg.remove_waters)
    ids = atoms.res_id
    for chain in np.unique(atoms.chain_id):  # res_id order check on the first transformation
        m = atoms.chain_id == chain
        if "transformation_id" in atoms.get_annotation_categories():
            m &= atoms.transformation_id == atoms.transformation_id[0]
        if np.any(np.diff(ids[m]) < 0):
            message = f"res_id values are not in non-decreasing order for chain '{chain}'"
            raise ValueError(message)
    cat = {}
    if block is not None:
        for name in ("entity", "entity_poly", "entity_poly_seq"):
            if name in block:
                cat[name] = _category(block, name)
    info = build_chain_info(atoms, cat.get("entity"), cat.get("entity_poly"), cat.get("entity_poly_seq"))
    if "auth_seq_id" in atoms.get_annotation_categories():
        nonpoly = ~np.array([info[c]["is_polymer"] for c in atoms.chain_id.tolist()], bool)
        if nonpoly.any():
            auth = atoms.auth_seq_id
            for chain in np.unique(atoms.chain_id[nonpoly]):
                cm = atoms.chain_id == chain
                new = []
                for rid in info[str(chain)]["res_id"]:
                    new.append(int(auth[(atoms.res_id == rid) & cm][0]))
                info[str(chain)]["res_id"] = new
            atoms.res_id[nonpoly] = auth[nonpoly]
    atoms.set_annotation("is_polymer", np.array([info[c]["is_polymer"] for c in atoms.chain_id.tolist()], bool))
    ct = np.zeros(len(atoms), np.int8)
    for chain in np.unique(atoms.chain_id):
        ct[atoms.chain_id == chain] = info[str(chain)]["chain_type"].value
    atoms.set_annotation("chain_type", ct)
    if cfg.convert_mse_to_met:
        atoms = mse_to_met(atoms, info)
    if cfg.add_missing_atoms:
        atoms = standardize_atom_names(atoms)
        if cfg.hydrogen_policy == "remove":
            atoms = atoms[~np.isin(atoms.element, tuple(_H))]
        atoms = add_missing_atoms(atoms, info, cfg.hydrogen_policy)
        from foldjet.structure.aw_funcs import standardize_order  # noqa: PLC0415

        atoms = atoms[standardize_order(atoms)]
        atoms = add_annotations_from_ccd(atoms)
    if block is not None and "struct_conn" in block:
        types = {x.lower() for x in block.strings("struct_conn", "conn_type_id")}
        if types & set(cfg.add_bond_types_from_struct_conn):
            raise _custom_missing("covalent / metal struct_conn bonds")
    custom = _chem_comp_bond_overrides(block) if block is not None else None
    atoms = infer_bonds_from_residue_names(atoms, custom, sanitize=cfg.add_missing_atoms)
    if atoms.bonds is not None:
        bonds = atoms.bonds.as_array()
        metal = np.isin(np.char.upper(atoms.element.astype(str)), list(K.METAL_ELEMENTS))
        if metal.any() and len(bonds):
            hit = metal[bonds[:, 0]] | metal[bonds[:, 1]]
            bonds[hit, 2] = int(BondType.COORDINATION)
            atoms.bonds = BondList(len(atoms), bonds)
    if cfg.fix_arginines:
        atoms = resolve_arginine_naming(atoms)
    if cfg.long_bond_policy != "keep":
        raise _custom_missing(f"long_bond_policy={cfg.long_bond_policy!r}")
    if cfg.remove_ccds:
        n0 = len(atoms)
        atoms = remove_components(atoms, remove_waters=False, remove_ccds=tuple(cfg.remove_ccds))
        if len(atoms) != n0:
            present = set(atoms.chain_id.tolist())
            info = {c: v for c, v in info.items() if c in present}
            for chain, v in info.items():
                keep = ~np.isin(v["res_name"], [c.upper() for c in cfg.remove_ccds]) | np.isin(v["res_id"], atoms.res_id[atoms.chain_id == chain])
                if not keep.all():
                    for k in ("res_id", "res_name"):
                        v[k] = np.asarray(v[k])[keep].tolist()
                    _update_sequences(v)
    if cfg.hydrogen_policy == "remove" and not cfg.add_missing_atoms:
        raise _custom_missing("hydrogen removal without add_missing_atoms")
    if cfg.add_id_and_entity_annotations:
        atoms = add_id_and_entity_annotations(atoms)
    from foldjet.structure.aw_annotator import ensure_annotations  # noqa: PLC0415

    ensure_annotations(atoms, "atomic_number", "chem_comp_type")
    for tmp in ("leaving_atom_flag", "is_leaving_atom", "is_n_terminal_atom", "is_c_terminal_atom", "index"):
        if tmp in atoms.get_annotation_categories():
            atoms.del_annotation(tmp)
    _ = ChainType
    return atoms, info


def _assemble(atoms: AtomArray, info: dict, block: Any, cfg: Any, build_assembly: Any, metadata: dict) -> dict:  # noqa: ANN401
    from foldjet.structure.aw_funcs import add_iid_annotations  # noqa: PLC0415

    extra = {"assembly_gen_category": None, "struct_oper_category": None}
    if "transformation_id" in atoms.get_annotation_categories():
        atoms = add_iid_annotations(atoms, overwrite=True)
        assemblies = {"1": atoms}
    else:
        if block is not None and "pdbx_struct_oper_list" in block and "pdbx_struct_assembly_gen" in block:
            if build_assembly is not None:
                raise _custom_missing("assemblies built from pdbx_struct_assembly_gen / pdbx_struct_oper_list")
            extra["assembly_gen_category"] = _category(block, "pdbx_struct_assembly_gen")
            extra["struct_oper_category"] = _category(block, "pdbx_struct_oper_list")
        else:
            chains = list(info)
            extra["assembly_gen_category"] = {"assembly_id": np.array(["1"]), "oper_expression": np.array(["1"]), "asym_id_list": np.array([",".join(chains)])}
            extra["struct_oper_category"] = _identity_oper()
        if build_assembly is not None:
            raise _custom_missing("building assemblies from an asymmetric unit")
        assemblies = {}
    metadata["crystallization_details"] = {"pH": None}
    if block is not None and "exptl_crystal_grow" in block:
        raise _custom_missing("crystallisation details")
    if block is not None and "msa_paths_by_chain_id" in block:
        raise _custom_missing("msa_paths_by_chain_id")
    if block is not None and any(c in block for c in ("pdbx_entity_nonpoly", "pdbx_binding_assembly")):
        raise _custom_missing("ligand-of-interest categories")
    return {"chain_info": info, "ligand_info": {"has_ligand_of_interest": False, "ligand_of_interest": []},
            "asym_unit": AtomArrayStack([atoms]), "assemblies": assemblies, "metadata": metadata, "extra_info": extra}


def _identity_oper() -> dict:
    cols = {"id": "1", "type": "identity operation", "name": "1_555", "symmetry_operation": "x,y,z"}
    for i in (1, 2, 3):
        for j in (1, 2, 3):
            cols[f"matrix[{i}][{j}]"] = "1.0000000000" if i == j else "0.0000000000"
        cols[f"vector[{i}]"] = "0.0000000000"
    return {k: np.array([v]) for k, v in cols.items()}


def parse(source: Any, *, config: Any = None, **kwargs: Any) -> dict:  # noqa: ANN401
    from foldjet.structure import cif_out  # noqa: F401, PLC0415
    from foldjet.structure.aw_parse import ParseConfig  # noqa: PLC0415
    from foldjet.structure.io import read_cif_block  # noqa: PLC0415

    if isinstance(config, str) or kwargs:
        raise _custom_missing("config presets / bare keyword options")
    cfg = config or ParseConfig()
    if cfg.load_standard_annotations or cfg.return_atom_array_plus:
        raise _custom_missing("load_standard_annotations / return_atom_array_plus in parse()")
    path = Path(source)
    if ".cif" not in path.name and ".mmcif" not in path.name:
        raise _custom_missing(f"file type of {path.name}")
    block = read_cif_block(_read_bytes(path))
    atoms, model_ids = _atoms_from_atom_site(block, cfg.model)
    meta = {"id": path.stem if "entry" not in block else block.text("entry", "id"), "method": None, "deposition_date": None,
            "release_date": None, "resolution": None, "extra_metadata": None}
    atoms, info = _prepare(atoms, block, cfg)
    return _assemble(atoms, info, block, cfg, cfg.build_assembly, meta)


def parse_atom_array(source: Any, *, config: Any = None, **kwargs: Any) -> dict:  # noqa: ANN401
    from foldjet.structure.aw_parse import PrepareConfig  # noqa: PLC0415
    from foldjet.structure.plus import as_atom_array_plus  # noqa: PLC0415

    if isinstance(config, str) or kwargs:
        raise _custom_missing("config presets / bare keyword options")
    cfg = config or PrepareConfig()
    atoms = source[0] if isinstance(source, AtomArrayStack) else source
    atoms, info = _prepare(atoms.copy(), None, cfg)
    out = _assemble(atoms, info, None, cfg, "all", {})
    if cfg.return_atom_array_plus:
        out["asym_unit"] = AtomArrayStack([as_atom_array_plus(out["asym_unit"][0])])
        out["assemblies"] = {k: AtomArrayStack([as_atom_array_plus(v if not isinstance(v, AtomArrayStack) else v[0])]) for k, v in out["assemblies"].items()}
    else:
        out["assemblies"] = {k: AtomArrayStack([v]) for k, v in out["assemblies"].items()}
    return out



def _box_vectors(a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Crystallographic box vectors (rows) of a unit cell, float32."""
    al, be, ga = np.deg2rad([alpha, beta, gamma])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    vol = a * b * c * np.sqrt(1 - np.cos(al) ** 2 - np.cos(be) ** 2 - np.cos(ga) ** 2 + 2 * np.cos(al) * np.cos(be) * np.cos(ga))
    return np.array([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0], [cx, cy, vol / (a * b * np.sin(ga))]], dtype=np.float32)
