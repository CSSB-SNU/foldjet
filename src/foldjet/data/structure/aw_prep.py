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

from foldjet.data.structure import _aw_constants as K
from foldjet.data.structure.atomarray import AtomArray, BondList, BondType
from foldjet.data.structure.aw_ids import _components, add_id_and_entity_annotations

_H = frozenset(K.HYDROGEN_LIKE_SYMBOLS)
_NON_HETERO = frozenset(
    [
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "PYL",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "SEC",
        "A",
        "DA",
        "G",
        "DG",
        "C",
        "DC",
        "U",
        "DT",
    ]
)  # residues with ATOM records (ported list)
_ORDER = K.BIOTITE_BOND_TYPE_TO_BOND_ORDER
_BOND_ORDER_NUM = [
    _ORDER[n]
    for n in (
        "ANY",
        "SINGLE",
        "DOUBLE",
        "TRIPLE",
        "QUADRUPLE",
        "AROMATIC_SINGLE",
        "AROMATIC_DOUBLE",
        "AROMATIC_TRIPLE",
        "COORDINATION",
        "SINGLE",
    )
]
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
}  # formal-charge changes of a link product (ported table)


class AtomArrayStack:
    """Models of one structure: shared annotations and bonds (``_base``), coordinates ``[M, N, 3]``."""

    def __init__(self, models: list[AtomArray]) -> None:
        object.__setattr__(self, "_base", models[0])
        self.coord = np.stack([m.coord for m in models])

    @classmethod
    def _of(cls, base: Any, coord: np.ndarray) -> AtomArrayStack:
        out = cls.__new__(cls)
        object.__setattr__(out, "_base", base)
        out.coord = coord
        return out

    def stack_depth(self) -> int:
        return len(self.coord)

    def __len__(self) -> int:
        return len(self.coord)

    def array_length(self) -> int:
        return len(self._base)

    def __getattr__(self, name: str) -> Any:
        if name in ("_base", "coord"):
            raise AttributeError(name)
        return getattr(self._base, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("coord", "_base"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._base, name, value)

    def copy(self) -> AtomArrayStack:
        return self._of(self._base.copy(), self.coord.copy())

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, tuple) and len(index) == 2:
            models, atoms = index
            base = self._base[atoms]
            return self._of(base, np.ascontiguousarray(self.coord[models][:, atoms]))
        if isinstance(index, (int, np.integer)):
            out = self._base.copy()
            out.coord = self.coord[index].copy()
            return out
        if isinstance(index, slice | list | np.ndarray):
            return self._of(self._base, self.coord[index])
        raise NotImplementedError(
            f"AtomArrayStack index {type(index)} is not supported"
        )

    def get_per_stack_annotation_categories(self) -> list[str]:
        return []

    def mask(self, expr: str) -> np.ndarray:
        from foldjet.data.structure import aw_query

        return aw_query.mask(self, expr)

    def idxs(self, expr: str) -> np.ndarray:
        return np.flatnonzero(self.mask(expr))


def _custom_missing(what: str) -> NotImplementedError:
    return NotImplementedError(
        f"native parse: {what} is not implemented (the input needs it; no fallback)"
    )


# --------------------------------------------------------------------------- component templates
def _ccd():
    from foldjet.data.structure.aw_ccd import ccd_index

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
    t.set_annotation(
        "charge", np.nan_to_num(block.floats(c, "charge"), nan=0.0).astype(np.int8)
    )
    ctype = (
        block.text("chem_comp", "type").strip().strip("'\"").upper()
        if "chem_comp" in block and block.has("chem_comp", "type")
        else "OTHER"
    )
    t.set_annotation(
        "chem_comp_type", np.full(n, ctype, dtype=f"<U{K.MAX_CHEM_TYPE_LENGTH}")
    )
    t.set_annotation("hetero", np.full(n, code not in _NON_HETERO))

    def col(item: str) -> np.ndarray:
        return block.strings(c, item) if block.has(c, item) else np.full(n, "", "U1")

    t.set_annotation("is_aromatic", _flag(col("pdbx_aromatic_flag")))
    t.set_annotation("is_leaving_atom", _flag(col("pdbx_leaving_atom_flag")))
    from foldjet.data.structure.aw_ccd import CUSTOM_ONLY

    for name, item, flag in (
        ("alt_atom_id", "alt_atom_id", False),
        ("stereo", "pdbx_stereo_config", False),
        ("is_backbone_atom", "pdbx_backbone_atom_flag", True),
        ("is_n_terminal_atom", "pdbx_n_terminal_atom_flag", True),
        ("is_c_terminal_atom", "pdbx_c_terminal_atom_flag", True),
    ):
        if code in CUSTOM_ONLY and not block.has(c, item):
            continue  # a component defined by the file carries only the columns the file authors
        t.set_annotation(name, _flag(col(item)) if flag else col(item))
    if "chem_comp_bond" in block:
        from foldjet.data.structure.aw_funcs import _BOND_ORDER

        b = "chem_comp_bond"
        pos = {nm: i for i, nm in enumerate(names.tolist())}
        rows = [
            (pos[x], pos[y], _BOND_ORDER.get((o.upper(), f), 0))
            for x, y, o, f in zip(
                block.strings(b, "atom_id_1"),
                block.strings(b, "atom_id_2"),
                block.strings(b, "value_order"),
                block.strings(b, "pdbx_aromatic_flag"),
                strict=True,
            )
            if x in pos and y in pos
        ]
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
            if all(flags[i] for i in (h or comp)):
                out.setdefault(str(t.atom_name[centre]), []).append(sorted(comp))
    return {
        p: tuple(tuple(str(t.atom_name[i]) for i in g) for g in sorted(gs, key=min))
        for p, gs in out.items()
    }


@functools.lru_cache(maxsize=2048)
def leaving_groups(code: str) -> dict[str, tuple[tuple[str, ...], ...]]:
    if code in K.DO_NOT_MATCH_CCD:
        return {}
    t = _base_template(code)
    return {} if t is None else _topology_leaving_groups(t)


@functools.lru_cache(maxsize=2048)
def _atom_names(
    code: str,
) -> tuple[frozenset[str], frozenset[str], dict[str, str]] | None:
    t = _base_template(code)
    if t is None:
        return None
    std = frozenset(t.atom_name.tolist())
    alt_ids = (
        t.alt_atom_id.tolist()
        if "alt_atom_id" in t.get_annotation_categories()
        else [""] * len(t)
    )
    alt = {
        a: s
        for a, s in zip(alt_ids, t.atom_name.tolist(), strict=True)
        if a not in ("", "?", ".")
    }
    return std, frozenset(alt), alt


# --------------------------------------------------------------------------- sequence helpers
@functools.lru_cache(maxsize=4096)
def _comp_info(code: str) -> tuple[str | None, str | None]:
    """``(chem_comp type, one-letter code)`` of a component (``None``: not in the CCD)."""
    from foldjet.data.structure.aw_ccd import get_chem_comp_type

    index = _ccd()
    if (
        code in K.STANDARD_AA
        or code in K.STANDARD_DNA
        or code in K.STANDARD_RNA
        or code in index
    ):
        ctype = get_chem_comp_type(code)
    else:
        return None, None
    one = None
    if code in index:
        block = index.block(code)
        if "chem_comp" in block and block.has("chem_comp", "one_letter_code"):
            one = block.text("chem_comp", "one_letter_code").strip()
            if (
                block.has("chem_comp", "three_letter_code")
                and block.text("chem_comp", "three_letter_code").strip() != code
            ):
                one = None  # the reference maps by three-letter code: components whose code differs from their id have no entry
    return ctype, one


def _one_letter(code: str, chain_type: Any, canonical: bool) -> str:
    from foldjet.data.structure.aw_providers import ChainType, ChainTypeInfo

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


def _sequences(res_names: list[str], chain_type: Any) -> tuple[str, str]:
    from foldjet.data.structure.aw_providers import ChainType

    if ChainType(int(chain_type)).is_polymer():
        return (
            "".join(_one_letter(r, chain_type, False) for r in res_names),
            "".join(_one_letter(r, chain_type, True) for r in res_names),
        )
    return "X" * len(res_names), "X" * len(res_names)


def _update_sequences(info: dict) -> None:
    (
        info["processed_entity_non_canonical_sequence"],
        info["processed_entity_canonical_sequence"],
    ) = _sequences(info["res_name"], info["chain_type"])


def _infer_chain_type(seq: list[str]) -> Any:
    from foldjet.data.structure.aw_ccd import get_chem_comp_type
    from foldjet.data.structure.aw_providers import ChainType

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


def build_chain_info(
    atoms: AtomArray,
    entity: dict | None = None,
    entity_poly: dict | None = None,
    entity_poly_seq: dict | None = None,
) -> dict:
    from foldjet.data.structure.aw_providers import ChainType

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
        info[chain] = {
            "chain_type": ct,
            "is_polymer": ct.is_polymer(),
            "res_id": atoms.res_id[starts][sel].tolist(),
            "res_name": seq,
        }
        if "label_entity_id" in cats:
            info[chain]["label_entity"] = str(
                atoms.label_entity_id[atoms.chain_id == chain][0]
            )
    if entity is not None or entity_poly is not None:
        if not any("label_entity" in v for v in info.values()):
            message = "Entity data provided (entity/entity_poly) but no chains have label_entity field."
            raise ValueError(message)
        ent = (
            {
                str(e): {k: str(v[i]) for k, v in entity.items()}
                for i, e in enumerate(entity["id"])
            }
            if entity and "id" in entity
            else {}
        )
        poly = (
            {
                str(e): {k: str(v[i]) for k, v in entity_poly.items()}
                for i, e in enumerate(entity_poly["entity_id"])
            }
            if entity_poly and "entity_id" in entity_poly
            else {}
        )
        for v in info.values():
            eid = v.get("label_entity")
            if not eid:
                continue
            ed, pd = ent.get(eid, {}), poly.get(eid, {})
            ec = ed.get("pdbx_ec", "?")
            v["ec_numbers"] = (
                [x.strip() for x in ec.split(",")] if ec and ec != "?" else []
            )
            if "pdbx_seq_one_letter_code_can" in pd:
                v["unprocessed_entity_canonical_sequence"] = pd[
                    "pdbx_seq_one_letter_code_can"
                ].replace("\n", "")
            if "pdbx_seq_one_letter_code" in pd:
                v["unprocessed_entity_non_canonical_sequence"] = pd[
                    "pdbx_seq_one_letter_code"
                ].replace("\n", "")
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
            v["has_sequence_heterogeneity"] = (
                bool(np.any(entity_poly_seq["hetero"][m].astype(str) == "y"))
                if "hetero" in entity_poly_seq
                else False
            )
            ids, names = (
                entity_poly_seq["num"][m].astype(int),
                entity_poly_seq["mon_id"][m],
            )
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


def _chain_type_from_name(name: str) -> Any:
    from foldjet.data.structure.aw_providers import ChainType

    return ChainType.as_enum(_MMCIF_TYPES.get(name.strip().lower(), name))


_MMCIF_TYPES = {
    "polypeptide(l)": "POLYPEPTIDE_L",
    "polypeptide(d)": "POLYPEPTIDE_D",
    "polydeoxyribonucleotide": "DNA",
    "polyribonucleotide": "RNA",
    "polydeoxyribonucleotide/polyribonucleotide hybrid": "DNA_RNA_HYBRID",
    "cyclic-pseudo-peptide": "CYCLIC_PSEUDO_PEPTIDE",
    "peptide nucleic acid": "PEPTIDE_NUCLEIC_ACID",
    "other": "OTHER_POLYMER",
    "non-polymer": "NON_POLYMER",
    "branched": "BRANCHED",
    "macrolide": "MACROLIDE",
    "water": "WATER",
}


# --------------------------------------------------------------------------- atom-level steps
def _keep(atoms: AtomArray, keep: np.ndarray) -> AtomArray:
    return atoms if keep.all() else atoms[keep]


def remove_components(
    atoms: AtomArray, remove_waters: bool = True, remove_ccds: tuple = ()
) -> AtomArray:
    if not remove_ccds and not remove_waters:
        return atoms
    drop = {c.upper() for c in remove_ccds} | (
        set(K.WATER_LIKE_CCDS) if remove_waters else set()
    )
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
    from foldjet.data.structure.aw_funcs import standardize_order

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
                message = (
                    f"Atom '{nm}' in residue {code} (chain {atoms.chain_id[s]}, res_id {atoms.res_id[s]}) matches neither "
                    "standard nor alternative CCD names. If this is a custom component, provide its chem_comp_atom and chem_comp_bond definitions."
                )
                raise ValueError(message)
    return _keep(atoms, keep)


def _common_concat(parts: list[AtomArray]) -> AtomArray:
    """Concatenation keeping the annotations every part has (biotite's rule for differing sets)."""
    from foldjet.data.structure.atomarray import concatenate

    common = [
        n
        for n in parts[0].get_annotation_categories()
        if all(n in p.get_annotation_categories() for p in parts[1:])
    ]
    trimmed = []
    for p in parts:
        q = p.copy() if len(p.get_annotation_categories()) != len(common) else p
        for n in set(q.get_annotation_categories()) - set(common):
            q.del_annotation(n)
        trimmed.append(q)
    return concatenate(trimmed)


def _residue_starts(
    chain: np.ndarray, res_id: np.ndarray, ins: np.ndarray, name: np.ndarray
) -> np.ndarray:
    """Residue starts (and the exclusive end) of a chain's columns, as ``AtomArray.get_residue_starts``."""
    n = len(chain)
    change = np.zeros(n, bool)
    change[0] = True
    for col in (chain, res_id, ins, name):
        change[1:] |= col[1:] != col[:-1]
    return np.append(np.flatnonzero(change), n)


@functools.lru_cache(maxsize=8192)
def _missing_of(code: str, hydrogen_policy: str, have: frozenset) -> tuple | None:
    """``(template annotations of the missing atoms, their number)`` for a residue holding the atoms ``have``; ``None``: nothing to add."""
    t = get_template(code, hydrogen_policy)
    if t is None:
        return None
    if have is None:
        sel = np.arange(len(t))
    else:
        tn = t.atom_name.tolist()
        if not have <= set(tn):
            return None
        sel = np.flatnonzero(~np.isin(t.atom_name, list(have)))
        if not len(sel):
            return None
    return {n: t.get_annotation(n)[sel] for n in t.get_annotation_categories()}, len(
        sel
    )


def add_missing_atoms(
    atoms: AtomArray, chain_info: dict, hydrogen_policy: str = "keep"
) -> AtomArray:
    from foldjet.data.structure.aw_providers import ChainType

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
    specs: list[
        tuple[dict, int, dict]
    ] = []  # (template columns, atoms, scalar annotations) per inserted piece
    positions: list[int] = []
    alt_dtype = atoms.label_alt_id.dtype if "label_alt_id" in cats else None
    for ident in ids[np.sort(first)]:
        idx = np.flatnonzero(ids == ident)
        chain = str(atoms.chain_id[idx[0]])
        if chain not in chain_info:
            message = f"Chain ID {chain} (from chain_identifier {ident}) not found in chain_info_dict!"
            raise AssertionError(message)
        ci = chain_info[chain]
        seq, res_ids = ci["res_name"], ci["res_id"]
        chain_type = ChainType.as_enum(ci["chain_type"])
        s_chain, s_rid, s_ins, s_name, s_atom = (
            atoms.get_annotation(n)[idx]
            for n in ("chain_id", "res_id", "ins_code", "res_name", "atom_name")
        )
        rs = _residue_starts(s_chain, s_rid, s_ins, s_name)
        keys: dict[tuple[int, int], tuple[int, int]] = {}
        seen: dict[int, int] = {}
        for s, e, r in zip(
            rs[:-1].tolist(), rs[1:].tolist(), s_rid[rs[:-1]].tolist(), strict=True
        ):
            keys[(r, seen.get(r, 0))] = (s, e)
            seen[r] = seen.get(r, 0) + 1
        sorted_keys = sorted(keys)
        rank = {k: i for i, k in enumerate(sorted_keys)}
        level = {
            n: atoms.get_annotation(n)[idx[0]]
            for n in (
                *K.CHAIN_LEVEL_ANNOTATIONS,
                *K.PN_UNIT_LEVEL_ANNOTATIONS,
                *K.MOLECULE_LEVEL_ANNOTATIONS,
                *K.TRANSFORMATION_LEVEL_ANNOTATIONS,
            )
            if n in cats
        }
        level["chain_type"], level["is_polymer"] = (
            np.int8(chain_type),
            chain_type.is_polymer(),
        )
        res_level = {
            n: atoms.get_annotation(n)[idx[rs[:-1]]]
            for n in K.RESIDUE_LEVEL_ANNOTATIONS
            if n in cats
        }
        alt_scalar = (
            np.array(".", dtype=alt_dtype)[()]
            if alt_dtype is not None
            else np.str_(".")
        )
        nan, zero = np.float64("nan"), np.float64(0.0)
        seen_res: dict[int, int] = {}
        for code, rid in zip(seq, res_ids, strict=True):
            rid = int(rid)
            rk = (rid, seen_res.get(rid, 0))
            seen_res[rid] = rk[1] + 1
            hit = keys.get(rk)
            if hit is None:
                got = _missing_of(code, hydrogen_policy, None)
                if got is None:
                    message = f"Cannot add completely missing residue {code} (res_id={rid}, chain={chain}): no CCD template available."
                    raise ValueError(message)
                scal = {
                    **level,
                    "res_id": np.int64(rid),
                    "occupancy": zero,
                    "b_factor": nan,
                    "label_alt_id": alt_scalar,
                }
            else:
                s, e = hit
                if str(s_name[s]) != code:
                    message = f"Mismatch: residue ID {rid} in chain {chain} has name {s_name[s]} instead of {code}"
                    raise AssertionError(message)
                got = _missing_of(
                    code, hydrogen_policy, frozenset(s_atom[s:e].tolist())
                )
                if got is None:
                    continue
                r_index = int(np.searchsorted(rs[:-1], s))
                scal = {
                    **level,
                    "occupancy": zero,
                    "b_factor": nan,
                    **{n: v[r_index] for n, v in res_level.items()},
                }
                if alt_dtype is not None:
                    scal["label_alt_id"] = alt_scalar
            nxt = rank.get(rk)
            nxt = (nxt + 1) if nxt is not None else bisect.bisect_left(sorted_keys, rk)
            pos = (
                int(idx[-1]) + 1
                if nxt >= len(sorted_keys)
                else int(idx[keys[sorted_keys[nxt]][0]])
            )
            specs.append((got[0], got[1], scal))
            positions.append(pos)
    if not specs:
        return atoms
    n_old, lens = len(atoms), np.array([g for _, g, _ in specs])
    n_new = int(lens.sum())
    # the annotations every part carries survive (biotite's rule for differing sets), in the order of the existing array
    piece_keys = [set(t) | set(s) for t, _, s in specs]
    common = [n for n in cats if all(n in pk for pk in piece_keys)]
    out = AtomArray(n_old + n_new, _defaults=False)
    pos_arr = np.repeat(np.asarray(positions, np.intp), lens)
    order = np.argsort(
        np.concatenate((2 * np.arange(n_old) + 1, 2 * pos_arr)), kind="stable"
    )
    for n in common:
        parts = []
        if all(n in s for _, _, s in specs):
            vals = [s[n] for _, _, s in specs]
            dt = np.result_type(*[np.asarray(v).dtype for v in vals])
            parts = np.repeat(np.array(vals, dtype=dt), lens)
        else:
            parts = np.concatenate(
                [np.full(g, s[n]) if n in s else t[n] for t, g, s in specs]
            )
        out._annot[n] = np.concatenate([atoms.get_annotation(n), parts])[order]
    coord = np.full((n_old + n_new, 3), np.nan, np.float32)
    coord[:n_old] = atoms.coord
    object.__setattr__(out, "coord", coord[order])
    object.__setattr__(out, "box", atoms.box)
    inverse = np.empty(len(order), np.int64)
    inverse[order] = np.arange(len(order))
    rows = (
        atoms.bonds.as_array()
        if atoms.bonds is not None and len(atoms.bonds)
        else np.zeros((0, 3), np.int64)
    )
    rows = rows.copy()
    rows[:, :2] = inverse[rows[:, :2]]
    object.__setattr__(out, "bonds", BondList(len(order), rows))
    return out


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


def infer_bonds_from_residue_names(
    atoms: AtomArray, custom: dict | None, sanitize: bool
) -> AtomArray:
    """Residue bonds (component tables, file overrides), polymer links, and - when ``sanitize`` - the link chemistry."""
    from foldjet.data.structure.aw_funcs import connect_via_residue_names

    if "charge" not in atoms.get_annotation_categories():
        message = "Bond inference requires a 'charge' annotation."
        raise AssertionError(message)
    if len(atoms) == 0:
        return atoms
    starts = atoms.get_residue_starts(add_exclusive_stop=True)
    plain = atoms.copy()
    plain.bonds = None
    glob = connect_via_residue_names(
        plain, inter_residue=False, custom_bond_dict=None
    ).as_array()  # layouts cached per residue type
    rows = [glob]
    if custom and any(str(n) in custom for n in np.unique(atoms.res_name)):
        names_all = atoms.atom_name.tolist()
        res_names = atoms.res_name
        merged_cache: dict = {}
        cuts = np.searchsorted(
            np.searchsorted(starts, glob[:, 0], side="right") - 1,
            np.arange(len(starts)),
        )
        rows = []
        for r in range(len(starts) - 1):
            s, e = int(starts[r]), int(starts[r + 1])
            b = glob[cuts[r] : cuts[r + 1]]
            if str(res_names[s]) in custom:
                layout = (str(res_names[s]), tuple(names_all[s:e]))
                local = merged_cache.get(layout)
                if local is None:
                    ov = custom[layout[0]]
                    names = {n: i for i, n in enumerate(layout[1])}
                    extra = [
                        (names[x], names[y], t)
                        for (x, y), t in ov.items()
                        if x in names and y in names
                    ]
                    local = b.copy()
                    local[:, :2] -= s
                    if extra:
                        from foldjet.data.structure.atomarray import (
                            BondList as BL,
                        )

                        local = (
                            BL(e - s, local)
                            .merge(BL(e - s, np.array(extra, np.int64)))
                            .as_array()
                        )
                    merged_cache[layout] = local
                b = local.copy()
                b[:, :2] += s
            rows.append(b)
    new = BondList(len(atoms), np.concatenate(rows)) if rows else BondList(len(atoms))
    atoms.bonds = new if atoms.bonds is None else atoms.bonds.merge(new)
    atoms = _add_polymer_bonds(atoms)
    return _resolve_link_chemistry(atoms) if sanitize else atoms


def _add_polymer_bonds(atoms: AtomArray) -> AtomArray:
    from foldjet.data.structure.aw_link import (
        polymerization_atoms,
        validate_polymer_bond_batch,
    )
    from foldjet.data.structure.aw_native import polymer_pairs
    from foldjet.data.structure.aw_providers import ChainType

    if atoms.bonds is None or "chain_type" not in atoms.get_annotation_categories():
        return atoms
    cats = atoms.get_annotation_categories()
    rs = atoms.get_residue_starts(add_exclusive_stop=True)
    n_res = len(rs) - 1
    if n_res < 2:
        return atoms
    from foldjet.data.structure.aw_funcs import residue_layouts

    first = rs[:-1]
    res_name, chain_type = atoms.res_name[first], atoms.chain_type[first]
    names = atoms.atom_name
    _, layout, rep = residue_layouts(atoms, chain_type)
    loc = np.full((len(rep), 2), -1, np.int64)
    for g, r0 in enumerate(rep.tolist()):
        s, e = int(rs[r0]), int(rs[r0 + 1])
        sites = polymerization_atoms(
            str(res_name[r0]), ChainType.as_enum(int(chain_type[r0]))
        )
        where = {nm: i for i, nm in reversed(list(enumerate(names[s:e].tolist())))}
        loc[g] = [
            where.get(sites[j], -1) if sites[j] is not None else -1 for j in (0, 1)
        ]
    at = loc[layout]
    p0 = np.where(at[:, 0] >= 0, first + at[:, 0], -1)
    p1 = np.where(at[:, 1] >= 0, first + at[:, 1], -1)
    chain = np.unique(atoms.chain_id[first], return_inverse=True)[1]
    tid = (
        np.unique(atoms.transformation_id[first], return_inverse=True)[1]
        if "transformation_id" in cats
        else np.zeros(n_res, np.int64)
    )
    res_of = np.repeat(np.arange(n_res), np.diff(rs))
    pairs = polymer_pairs(
        chain,
        tid,
        atoms.res_id[first].astype(np.int64),
        p0,
        p1,
        atoms.bonds.csr(),
        res_of,
        int(BondType.COORDINATION),
    )
    if len(pairs):
        validate_polymer_bond_batch(atoms, pairs)
        new = np.column_stack(
            [pairs, np.full(len(pairs), int(BondType.SINGLE), np.int64)]
        )
        atoms.bonds = atoms.bonds.merge(BondList(len(atoms), new))
    return atoms


def _resolve_link_chemistry(atoms: AtomArray) -> AtomArray:
    """Leaving groups, bond orders, valence repair and charges of every bond between residues (see ``aw_link``)."""
    from foldjet.data.structure.aw_link import resolve_link_chemistry

    return resolve_link_chemistry(atoms)


def linked_ok(group: tuple[str, ...], linked_names: set[str]) -> bool:
    return linked_names.isdisjoint(group)


# --------------------------------------------------------------------------- annotations from the component
_CCD_ANNOTS = (
    "charge",
    "stereo",
    "is_aromatic",
    "is_leaving_atom",
    "is_backbone_atom",
    "is_n_terminal_atom",
    "is_c_terminal_atom",
)


def add_annotations_from_ccd(atoms: AtomArray) -> AtomArray:
    """Fill ``charge`` / ``stereo`` / ``is_aromatic`` / ``is_leaving_atom`` / backbone / terminal flags where missing (native loop)."""
    from foldjet.data.structure import aw_native

    n = len(atoms)
    annots = _CCD_ANNOTS
    have = set(atoms.get_annotation_categories())
    starts = atoms.get_residue_starts()
    if not n:
        return atoms
    codes, cinv = np.unique(atoms.res_name[starts], return_inverse=True)
    unames, ninv = np.unique(atoms.atom_name, return_inverse=True)
    name_id = {s: i for i, s in enumerate(unames.tolist())}
    ncodes = len(codes)
    code_slot = np.full(ncodes, -1, np.int32)
    off = [0]
    tids: list[np.ndarray] = []
    tvals: list[list[np.ndarray]] = []
    has = np.zeros((7, max(ncodes, 1)), np.uint8)
    stereo_values: dict[str, int] = {"": 0, ".": 1, "?": 2}
    stereo_width = 1
    used = 0
    for k, code in enumerate(codes.tolist()):
        if code in K.DO_NOT_MATCH_CCD:
            continue
        t = _base_template(code)
        if t is None:
            continue
        tn = t.atom_name.tolist()
        pairs = sorted((name_id[x], r) for r, x in enumerate(tn) if x in name_id)
        rows = np.array([r for _, r in pairs], np.int64)
        tids.append(np.array([i for i, _ in pairs], np.int32))
        cats = t.get_annotation_categories()
        vals = []
        for a_i, a in enumerate(annots):
            if a in cats:
                has[a_i, used] = 1
                v = t.get_annotation(a)[rows]
                if a == "stereo":
                    stereo_width = max(stereo_width, v.dtype.itemsize // 4)
                    v = np.array(
                        [
                            stereo_values.setdefault(s, len(stereo_values))
                            for s in v.tolist()
                        ],
                        np.int32,
                    )
                vals.append(v.astype(np.int32))
            else:
                vals.append(np.zeros(len(rows), np.int32))
        tvals.append(vals)
        off.append(off[-1] + len(rows))
        code_slot[k] = used
        used += 1
    if not used:
        return atoms
    created = {a for a_i, a in enumerate(annots) if has[a_i, :used].any()}
    cols = np.zeros((7, n), np.int32)
    fixed: dict[str, np.ndarray] = {}
    for a_i, a in enumerate(annots):
        if a not in have:
            continue
        col = atoms.get_annotation(a)
        if a == "stereo":
            stereo_width = max(stereo_width, col.dtype.itemsize // 4)
            cols[a_i] = [
                stereo_values.setdefault(s, len(stereo_values)) for s in col.tolist()
            ]
        else:
            cols[a_i] = col
        fixed[a] = col
    ntv = int(off[-1])
    tv = np.zeros((7, max(ntv, 1)), np.int32)
    for a_i in range(7):
        if ntv:
            tv[a_i, :ntv] = np.concatenate([v[a_i] for v in tvals])
    stereo_miss = np.zeros(len(stereo_values), np.uint8)
    for s in ("", ".", "?"):
        stereo_miss[stereo_values[s]] = 1
    rcode = np.repeat(
        code_slot[cinv], np.diff(atoms.get_residue_starts(add_exclusive_stop=True))
    ).astype(np.int32)
    tid = np.concatenate(tids) if ntv else np.zeros(1, np.int32)
    aw_native.template_annotations(
        n,
        rcode,
        np.ascontiguousarray(ninv, np.int32),
        used,
        np.array(off, np.int64),
        tid,
        ntv,
        tv,
        has[:, :used].copy(),
        cols,
        stereo_miss,
    )
    inv_stereo = np.array(list(stereo_values), dtype=f"U{stereo_width}")
    for a_i, a in enumerate(annots):
        if a not in created and a not in have:
            continue
        if a == "stereo":
            out = inv_stereo[cols[a_i]]
        elif a == "charge":
            out = cols[a_i].astype(fixed[a].dtype if a in fixed else np.int8)
        else:
            out = cols[a_i].astype(bool)
        atoms.set_annotation(a, out)
    return atoms


def add_annotations_from_ccd_python(atoms: AtomArray) -> AtomArray:
    """Fill ``charge`` / ``stereo`` / ``is_aromatic`` / ``is_leaving_atom`` / backbone / terminal flags where missing."""
    n = len(atoms)
    annots = (
        "charge",
        "stereo",
        "is_aromatic",
        "is_leaving_atom",
        "is_backbone_atom",
        "is_n_terminal_atom",
        "is_c_terminal_atom",
    )
    have = set(atoms.get_annotation_categories())
    cols: dict[str, np.ndarray] = {
        a: atoms.get_annotation(a) for a in annots if a in have
    }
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
            _, ti, ri = np.intersect1d(
                t.atom_name, rn, assume_unique=True, return_indices=True
            )
            layouts[key] = (
                ri,
                [
                    (a, t.get_annotation(a)[ti])
                    for a in annots
                    if a in t.get_annotation_categories()
                ],
            )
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
        import zstandard

        return zstandard.ZstdDecompressor().decompressobj().decompress(raw)
    if name.endswith((".gz", ".gzip")):
        return gzip.decompress(raw)
    return raw


def _category(block: Any, name: str) -> dict[str, np.ndarray] | None:
    if name not in block:
        return None
    memo = block.__dict__.setdefault(
        "_category_memo", {}
    )  # a file's models share one block: its columns are read once
    if name not in memo:
        memo[name] = {item: block.strings(name, item) for item in block.items(name)}
    return {item: col.copy() for item, col in memo[name].items()}


def _chem_comp_bond_overrides(block: Any) -> dict | None:
    if "chem_comp_bond" not in block:
        return None
    if "_bond_overrides_memo" in block.__dict__:
        return block.__dict__["_bond_overrides_memo"]
    from foldjet.data.structure.aw_funcs import _BOND_ORDER

    out: dict[str, dict] = {}
    c = "chem_comp_bond"
    for code, a, b, o, f in zip(
        block.strings(c, "comp_id"),
        block.strings(c, "atom_id_1"),
        block.strings(c, "atom_id_2"),
        block.strings(c, "value_order"),
        block.strings(c, "pdbx_aromatic_flag"),
        strict=True,
    ):
        out.setdefault(code, {})[tuple(sorted((a, b)))] = _BOND_ORDER.get(
            (o.upper(), f), 0
        )
    block.__dict__["_bond_overrides_memo"] = out
    return out


# --------------------------------------------------------------------------- pipeline
def _prepare(atoms: AtomArray, block: Any, cfg: Any) -> tuple[AtomArray, dict]:
    from foldjet.data.structure.aw_providers import ChainType

    cats = atoms.get_annotation_categories()
    if atoms.bonds is None:
        atoms.bonds = BondList(len(atoms))
    if "label_entity_id" not in cats:
        if "chain_entity" in cats:
            atoms.set_annotation("label_entity_id", atoms.chain_entity.astype(np.int16))
        else:
            _, inv = np.unique(
                atoms.chain_id, return_inverse=True
            )  # one entity id per chain, in order of first appearance
            first = np.unique(atoms.chain_id, return_index=True)[1]
            atoms.set_annotation(
                "label_entity_id", np.argsort(np.argsort(first))[inv].astype(np.int16)
            )
    if "occupancy" not in cats:
        atoms.set_annotation("occupancy", np.ones(len(atoms)))
    if "transformation_id" in atoms.get_annotation_categories():
        atoms.set_annotation("transformation_id", atoms.transformation_id.astype(str))
    atoms = remove_components(atoms, remove_waters=cfg.remove_waters)
    ids = atoms.res_id
    for chain in np.unique(
        atoms.chain_id
    ):  # res_id order check on the first transformation
        m = atoms.chain_id == chain
        if "transformation_id" in atoms.get_annotation_categories():
            m &= atoms.transformation_id == atoms.transformation_id[0]
        if np.any(np.diff(ids[m]) < 0):
            message = (
                f"res_id values are not in non-decreasing order for chain '{chain}'"
            )
            raise ValueError(message)
    cat = {}
    if block is not None:
        for name in ("entity", "entity_poly", "entity_poly_seq"):
            if name in block:
                cat[name] = _category(block, name)
    info = build_chain_info(
        atoms, cat.get("entity"), cat.get("entity_poly"), cat.get("entity_poly_seq")
    )
    if "auth_seq_id" in atoms.get_annotation_categories():
        nonpoly = ~np.array(
            [info[c]["is_polymer"] for c in atoms.chain_id.tolist()], bool
        )
        if nonpoly.any():
            auth = atoms.auth_seq_id
            for chain in np.unique(atoms.chain_id[nonpoly]):
                cm = atoms.chain_id == chain
                new = []
                for rid in info[str(chain)]["res_id"]:
                    new.append(int(auth[(atoms.res_id == rid) & cm][0]))
                info[str(chain)]["res_id"] = new
            atoms.res_id[nonpoly] = auth[nonpoly]
    atoms.set_annotation(
        "is_polymer",
        np.array([info[c]["is_polymer"] for c in atoms.chain_id.tolist()], bool),
    )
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
        from foldjet.data.structure.aw_funcs import standardize_order

        atoms = atoms[standardize_order(atoms)]
        atoms = add_annotations_from_ccd(atoms)
    if block is not None and "struct_conn" in block:
        from foldjet.data.structure.aw_link import struct_conn_bonds

        atoms.bonds = atoms.bonds.merge(
            struct_conn_bonds(
                atoms,
                block,
                tuple(cfg.add_bond_types_from_struct_conn),
                cfg.struct_conn_distance_policy,
                allow_missing_templates=not cfg.add_missing_atoms,
            )
        )
    if cfg.add_missing_atoms and atoms.bonds is not None and len(atoms.bonds):
        rows = atoms.bonds.as_array()
        rows[rows[:, 2] == int(BondType.ANY), 2] = int(BondType.SINGLE)
        atoms.bonds = BondList(len(atoms), rows)
    custom = _chem_comp_bond_overrides(block) if block is not None else None
    atoms = infer_bonds_from_residue_names(
        atoms, custom, sanitize=cfg.add_missing_atoms
    )
    if atoms.bonds is not None:
        bonds = atoms.bonds.as_array()
        metal = np.isin(
            np.char.upper(atoms.element.astype(str)), list(K.METAL_ELEMENTS)
        )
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
        atoms = remove_components(
            atoms, remove_waters=False, remove_ccds=tuple(cfg.remove_ccds)
        )
        if len(atoms) != n0:
            present = set(atoms.chain_id.tolist())
            info = {c: v for c, v in info.items() if c in present}
            for chain, v in info.items():
                keep = ~np.isin(
                    v["res_name"], [c.upper() for c in cfg.remove_ccds]
                ) | np.isin(v["res_id"], atoms.res_id[atoms.chain_id == chain])
                if not keep.all():
                    for k in ("res_id", "res_name"):
                        v[k] = np.asarray(v[k])[keep].tolist()
                    _update_sequences(v)
    if cfg.hydrogen_policy == "remove" and not cfg.add_missing_atoms:
        raise _custom_missing("hydrogen removal without add_missing_atoms")
    if cfg.add_id_and_entity_annotations:
        atoms = add_id_and_entity_annotations(atoms)
    from foldjet.data.structure.aw_annotator import ensure_annotations

    ensure_annotations(atoms, "atomic_number", "chem_comp_type")
    for tmp in (
        "leaving_atom_flag",
        "is_leaving_atom",
        "is_n_terminal_atom",
        "is_c_terminal_atom",
        "index",
    ):
        if tmp in atoms.get_annotation_categories():
            atoms.del_annotation(tmp)
    _ = ChainType
    return atoms, info


def _parse_oper_ids(expr: str) -> list[list[str]]:
    """Parse mmCIF ``oper_expression`` into lists of operator IDs to compose."""
    import re

    def _expand(part: str) -> list[str]:
        out: list[str] = []
        for tok in part.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "-" in tok:
                lo, hi = tok.split("-", 1)
                out.extend(str(i) for i in range(int(lo), int(hi) + 1))
            else:
                out.append(tok)
        return out

    groups = re.findall(r"\(([^)]+)\)", expr)
    if not groups:
        return [[op] for op in _expand(expr)]
    import itertools

    return [list(combo) for combo in itertools.product(*(_expand(g) for g in groups))]


def _build_assemblies(
    atoms: AtomArray,
    gen: dict[str, np.ndarray],
    oper: dict[str, np.ndarray],
    build_assembly: Any,
) -> dict[str, AtomArray]:
    """Build requested biological assemblies from ``pdbx_struct_assembly_gen`` and ``pdbx_struct_oper_list``."""
    from foldjet.data.structure.aw_funcs import (
        add_iid_annotations,
        concatenate_any,
    )

    ops: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    op_ids = [str(x) for x in oper["id"]]
    for idx, oid in enumerate(op_ids):
        mat = np.array(
            [
                [float(oper[f"matrix[{r}][{c}]"][idx]) for c in (1, 2, 3)]
                for r in (1, 2, 3)
            ],
            dtype=np.float64,
        )
        vec = np.array(
            [float(oper[f"vector[{r}]"][idx]) for r in (1, 2, 3)], dtype=np.float64
        )
        ops[oid] = (mat, vec)

    asm_col = [str(x) for x in gen["assembly_id"]]
    expr_col = [str(x) for x in gen["oper_expression"]]
    asym_col = [str(x) for x in gen["asym_id_list"]]
    all_ids = list(dict.fromkeys(asm_col))
    if build_assembly == "all":
        want = all_ids
    elif build_assembly == "first":
        want = all_ids[:1]
    elif isinstance(build_assembly, str):
        want = [build_assembly]
    else:
        want = [str(x) for x in build_assembly]

    result: dict[str, AtomArray] = {}
    for aid in want:
        parts: list[AtomArray] = []
        t_idx = 0
        for row_aid, expr, asym_str in zip(asm_col, expr_col, asym_col, strict=True):
            if row_aid != aid:
                continue
            asym_set = [c.strip() for c in asym_str.split(",") if c.strip()]
            sub = atoms[np.isin(atoms.chain_id, asym_set)]
            if len(sub) == 0:
                continue
            for op_chain in _parse_oper_ids(expr):
                cur = sub.copy()
                coords = np.asarray(cur.coord, dtype=np.float64)
                for oid in reversed(op_chain):
                    mat, vec = ops[oid]
                    coords = coords @ mat.T + vec
                cur.coord = coords.astype(cur.coord.dtype)
                cur.set_annotation(
                    "transformation_id", np.full(len(cur), str(t_idx), dtype=object)
                )
                t_idx += 1
                parts.append(cur)
        if not parts:
            continue
        merged = parts[0] if len(parts) == 1 else concatenate_any(parts)
        result[aid] = add_iid_annotations(merged, overwrite=True)
    return result


def _assemble(
    atoms: AtomArray,
    info: dict,
    block: Any,
    cfg: Any,
    build_assembly: Any,
    metadata: dict,
    *,
    stack: AtomArrayStack | None = None,
) -> dict:
    from foldjet.data.structure.aw_funcs import add_iid_annotations

    extra = {"assembly_gen_category": None, "struct_oper_category": None}
    if "transformation_id" in atoms.get_annotation_categories():
        atoms = add_iid_annotations(atoms, overwrite=True)
        assemblies = {"1": atoms}
    else:
        if (
            block is not None
            and "pdbx_struct_oper_list" in block
            and "pdbx_struct_assembly_gen" in block
        ):
            extra["assembly_gen_category"] = _category(
                block, "pdbx_struct_assembly_gen"
            )
            extra["struct_oper_category"] = _category(block, "pdbx_struct_oper_list")
        else:
            chains = list(info)
            extra["assembly_gen_category"] = {
                "assembly_id": np.array(["1"]),
                "oper_expression": np.array(["1"]),
                "asym_id_list": np.array([",".join(chains)]),
            }
            extra["struct_oper_category"] = _identity_oper()
        if build_assembly is not None:
            assemblies = _build_assemblies(
                atoms,
                extra["assembly_gen_category"],
                extra["struct_oper_category"],
                build_assembly,
            )
        else:
            assemblies = {}
    from foldjet.data.structure.aw_meta import (
        crystallization_details,
        ligand_of_interest,
    )

    metadata["crystallization_details"] = crystallization_details(block)
    if block is not None and "msa_paths_by_chain_id" in block:
        raise _custom_missing("msa_paths_by_chain_id")
    return {
        "chain_info": info,
        "ligand_info": ligand_of_interest(block)
        if block is not None
        else {"has_ligand_of_interest": False, "ligand_of_interest": []},
        "asym_unit": stack if stack is not None else AtomArrayStack([atoms]),
        "assemblies": assemblies,
        "metadata": metadata,
        "extra_info": extra,
    }


def _identity_oper() -> dict:
    cols = {
        "id": "1",
        "type": "identity operation",
        "name": "1_555",
        "symmetry_operation": "x,y,z",
    }
    for i in (1, 2, 3):
        for j in (1, 2, 3):
            cols[f"matrix[{i}][{j}]"] = "1.0000000000" if i == j else "0.0000000000"
        cols[f"vector[{i}]"] = "0.0000000000"
    return {k: np.array([v]) for k, v in cols.items()}


def _structure_difference(a: AtomArray, b: AtomArray) -> str | None:
    """What differs between two prepared models besides the coordinates (``None``: nothing)."""
    ca, cb = a.get_annotation_categories(), b.get_annotation_categories()
    if len(a) != len(b):
        return f"atom count {len(a)} vs {len(b)}"
    if sorted(ca) != sorted(cb):
        return "annotation sets"
    for k in ca:
        x, y = np.asarray(a.get_annotation(k)), np.asarray(b.get_annotation(k))
        if x.dtype != y.dtype or not np.array_equal(
            x, y, equal_nan=x.dtype.kind == "f"
        ):
            return f"annotation {k}"
    ba = None if a.bonds is None else {tuple(r) for r in a.bonds.as_array().tolist()}
    bb = None if b.bonds is None else {tuple(r) for r in b.bonds.as_array().tolist()}
    return None if ba == bb else "bonds"


class _Coords:
    """Just the coordinates of one model (what ``AtomArrayStack`` reads of the models after the first)."""

    def __init__(self, coord: np.ndarray) -> None:
        self.coord = coord


class _Shim:
    """The columns ``resolve_arginine_naming`` reads."""

    def __init__(self, atoms: AtomArray, coord: np.ndarray) -> None:
        self.res_name, self.atom_name, self.coord = (
            atoms.res_name,
            atoms.atom_name,
            coord,
        )

    def __len__(self) -> int:
        return len(self.res_name)


def _parse_unit(
    block: Any, atoms: AtomArray, coords: np.ndarray, cfg: Any, meta: dict
) -> dict:
    """One result.  Models whose coordinates are finite in the same places are prepared once: nothing in the preparation reads the
    coordinate values except the arginine naming, which is applied to each model afterwards; the atoms of the prepared model are
    traced back to the input atoms through a coordinate channel that carries the input index.
    """
    import dataclasses

    n_models = len(coords)
    if n_models == 1:
        am = atoms.copy()
        am.coord = np.ascontiguousarray(coords[0])
        am, info = _prepare(am, block, cfg)
        return _assemble(
            am,
            info,
            block,
            cfg,
            cfg.build_assembly,
            dict(meta),
            stack=AtomArrayStack([am]),
        )
    groups: dict[tuple[bytes, bytes], list[int]] = {}
    for m in range(n_models):
        c = coords[m]
        groups.setdefault(
            (np.isfinite(c).all(axis=-1).tobytes(), np.isnan(c).any(axis=-1).tobytes()),
            [],
        ).append(m)
    tracked_cfg = dataclasses.replace(cfg, fix_arginines=False)
    final: list[Any] = [None] * n_models
    base = info0 = None
    for members in groups.values():
        rep = coords[members[0]]
        finite = np.isfinite(rep).all(axis=-1)
        nan = np.isnan(rep).any(axis=-1)
        trace = np.zeros((len(rep), 3), np.float32)
        trace[:, 0] = np.arange(len(rep))
        trace[:, 1] = np.where(finite, 0.0, np.where(nan, np.nan, np.inf))
        am = atoms.copy()
        am.coord = trace
        am, info = _prepare(am, block, tracked_cfg)
        if base is None:
            base, info0 = am, info
        else:
            why = _structure_difference(base, am)
            if why:
                raise _custom_missing(f"models that differ after preparation ({why})")
        src = am.coord[:, 0]
        valid = ~np.isnan(src)
        where = src[valid].astype(np.int64)
        for m in members:
            cm = np.full((len(am), 3), np.nan, np.float32)
            cm[valid] = coords[m][where]
            if cfg.fix_arginines:
                resolve_arginine_naming(_Shim(am, cm))
            final[m] = cm
    base.coord = final[0]
    stack = AtomArrayStack([base, *(_Coords(c) for c in final[1:])])
    return _assemble(
        base, info0, block, cfg, cfg.build_assembly, dict(meta), stack=stack
    )


def parse(source: Any, *, config: Any = None, **kwargs: Any) -> dict | list[dict]:
    """A structure file read and prepared like the reference parser: a result dict, or a list of them (models of unequal size)."""
    from foldjet.data.structure import cif_out  # noqa: F401
    from foldjet.data.structure.aw_load import load_models
    from foldjet.data.structure.aw_meta import block_metadata
    from foldjet.data.structure.aw_parse import ParseConfig
    from foldjet.data.structure.io import read_cif_block

    if isinstance(config, str) or kwargs:
        raise _custom_missing("config presets / bare keyword options")
    cfg = config or ParseConfig()
    path = Path(source)
    if ".cif" not in path.name and ".mmcif" not in path.name:
        raise _custom_missing(f"file type of {path.name}")
    block = read_cif_block(_read_bytes(path))
    if cfg.load_standard_annotations and any(
        c.startswith("atomworks_") for c in block.categories()
    ):
        raise _custom_missing(
            "load_standard_annotations with embedded atomworks_* categories in parse()"
        )
    from foldjet.data.structure.aw_comp import analyse_components

    differ, texts = analyse_components(block)
    if differ:
        raise _custom_missing(
            "components defined in the file that differ from the dictionary: "
            + ", ".join(differ[:6])
        )
    from foldjet.data.structure.aw_comp import registered_components

    def _wrap_plus(res: dict) -> dict:
        if not cfg.return_atom_array_plus:
            return res
        from foldjet.data.structure.plus import as_atom_array_plus

        res["asym_unit"] = AtomArrayStack([as_atom_array_plus(res["asym_unit"][0])])
        res["assemblies"] = {
            k: AtomArrayStack(
                [as_atom_array_plus(v[0] if isinstance(v, AtomArrayStack) else v)]
            )
            for k, v in res["assemblies"].items()
        }
        return res

    with registered_components(texts):
        kind, payload, _ids = load_models(
            block, model=cfg.model, altloc=cfg.altloc, altloc_seed=cfg.altloc_seed
        )
        meta = block_metadata(block, path.stem)
        if kind == "list":
            return [
                _wrap_plus(_parse_unit(block, a, a.coord[None], cfg, meta))
                for a in payload
            ]
        atoms, coords = payload
        return _wrap_plus(_parse_unit(block, atoms, coords, cfg, meta))


def parse_atom_array(source: Any, *, config: Any = None, **kwargs: Any) -> dict:
    from foldjet.data.structure.aw_parse import PrepareConfig
    from foldjet.data.structure.plus import as_atom_array_plus

    if isinstance(config, str) or kwargs:
        raise _custom_missing("config presets / bare keyword options")
    cfg = config or PrepareConfig()
    atoms = source[0] if isinstance(source, AtomArrayStack) else source
    atoms, info = _prepare(atoms.copy(), None, cfg)
    out = _assemble(atoms, info, None, cfg, "all", {})
    if cfg.return_atom_array_plus:
        out["asym_unit"] = AtomArrayStack([as_atom_array_plus(out["asym_unit"][0])])
        out["assemblies"] = {
            k: AtomArrayStack(
                [as_atom_array_plus(v if not isinstance(v, AtomArrayStack) else v[0])]
            )
            for k, v in out["assemblies"].items()
        }
    else:
        out["assemblies"] = {
            k: AtomArrayStack([v]) for k, v in out["assemblies"].items()
        }
    return out
