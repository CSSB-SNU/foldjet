"""Template features: the query-aligned residues of single-chain template mmCIFs.

A template is the mmCIF of one polymer chain plus a query -> template residue map.
Its residues come from ``_pdbx_poly_seq_scheme`` (built from ``_entity_poly_seq``
or ``_atom_site`` when absent), unresolved ones included. Atoms come from the
first model, waters dropped; per residue the alternative location with the
highest occupancy wins, and atoms only another location has are kept. MSE becomes
MET (SE -> SD), and an arginine's NH1 / NH2 are named so that NH1 is the one
closer to CD.
"""

from __future__ import annotations

import dataclasses
import datetime
from typing import TYPE_CHECKING

import numpy as np

from foldjet.data.constants import atom_types, residue_names
from foldjet.data.featurise import cif
from foldjet.data.featurise.structure import (
    DNA_CHAIN,
    PROTEIN_CHAIN,
    RNA_CHAIN,
    WATER,
    str_id_to_int_id,
)
from foldjet.data.featurise.tokens import PaddingShapes, pad_to

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from foldjet.data.featurise.layout import AtomLayout
    from foldjet.data.featurise.query import FoldInput, Template

MAX_TEMPLATES = 4
MAX_TOKENS_WITHOUT_TEMPLATES = 4  # protein chains this short get none
_POLYMER = "polymer"
_NON_POLYMER = "non-polymer"
_OTHER = "other"
_NO_ALTLOC = (".", "?")
_WATER_NAMES = ("HOH", "DOD")
_STANDARDISED = {"B": "D", "J": "X", "O": "X", "U": "C", "Z": "E"}
_ONE_LETTER_TO_INT = {
    one: i
    for i, one in enumerate(residue_names.PROTEIN_TYPES_ONE_LETTER_WITH_UNKNOWN_AND_GAP)
}
_ARG_SWAPS = {"NH1": "NH2", "NH2": "NH1", "HH11": "HH21", "HH21": "HH11"}
_ARG_SWAPS |= {"HH12": "HH22", "HH22": "HH12"}
_DENSE = atom_types.DENSE_ATOM_NUM


class TemplateError(ValueError):
    """A template mmCIF that cannot be featurised."""


def _dense_to_atom37() -> np.ndarray:
    """Return, per protein type (and X, gap, nucleics: all N), dense slot -> atom37."""
    rows = []
    for one in residue_names.PROTEIN_TYPES_ONE_LETTER:
        names = atom_types.DENSE_ATOM[residue_names.PROTEIN_COMMON_ONE_TO_THREE[one]]
        row = [atom_types.ATOM37_ORDER[n] for n in names]
        rows.append(row + [0] * (_DENSE - len(row)))
    extra = residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP - len(rows)
    rows += [[0] * _DENSE for _ in range(extra)]
    return np.array(rows, dtype=np.int32)


_DENSE_TO_ATOM37 = _dense_to_atom37()


def _guess_polymer_type(residues: Sequence[str]) -> str:
    kinds = {
        **dict.fromkeys(residue_names.RNA_TYPES, RNA_CHAIN),
        **dict.fromkeys(("DA", "DG", "DC", "DT"), DNA_CHAIN),
        **dict.fromkeys(
            (*residue_names.PROTEIN_TYPES, residue_names.UNK), PROTEIN_CHAIN
        ),
        "MSE": PROTEIN_CHAIN,
    }
    counts = {PROTEIN_CHAIN: 0, RNA_CHAIN: 0, DNA_CHAIN: 0, _OTHER: 0}
    for residue in residues:
        kind = kinds.get(residue, _OTHER)
        if kind == PROTEIN_CHAIN:
            return kind
        counts[kind] += 1
    rank = {PROTEIN_CHAIN: 3, RNA_CHAIN: 2, DNA_CHAIN: 1, _OTHER: 0}
    return max(counts.items(), key=lambda item: (item[1], rank[item[0]]))[0]


def _complete_tables(c: dict[str, list[str]]) -> None:  # noqa: C901, PLR0912 - AF3 table fallbacks
    """Add ``_struct_asym`` / ``_entity`` / ``_entity_poly`` derived from atoms."""
    entities = c.get("_atom_site.label_entity_id", [])
    if entities and "_entity.id" not in c and set(entities) == {"?"}:
        entities = [str(str_id_to_int_id(a)) for a in c["_atom_site.label_asym_id"]]
        c["_atom_site.label_entity_id"] = entities
    if "_struct_asym.id" not in c:
        asyms = c.get("_atom_site.label_asym_id", [])
        if not entities or not asyms:
            message = "An mmCIF needs _struct_asym or atom entity / chain ids."
            raise TemplateError(message)
        pairs = list(dict.fromkeys(zip(entities, asyms, strict=True)))
        c["_struct_asym.entity_id"] = [e for e, _ in pairs]
        c["_struct_asym.id"] = [a for _, a in pairs]
    if "_entity.id" not in c:
        if "_atom_site.label_entity_id" in c:
            per_atom = entities
        else:
            of = dict(
                zip(c["_struct_asym.id"], c["_struct_asym.entity_id"], strict=True)
            )
            per_atom = [of[a] for a in c["_atom_site.label_asym_id"]]
        comps = c.get("_atom_site.label_comp_id", [])
        groups = c.get("_atom_site.group_PDB", [])
        ids, types, poly_ids, poly_types = [], [], [], []
        start = 0
        for i in range(1, len(per_atom) + 1):
            if i < len(per_atom) and per_atom[i] == per_atom[start]:
                continue
            res, grp = comps[start:i], groups[start:i]
            if not res or not grp:
                message = "Cannot guess an entity type without residues and groups."
                raise TemplateError(message)
            if all(g == "HETATM" for g in grp):
                kind = WATER if all(r in _WATER_NAMES for r in res) else _NON_POLYMER
            else:
                kind = _POLYMER
            ids.append(per_atom[start])
            types.append(kind)
            if kind == _POLYMER and "_entity_poly.entity_id" not in c:
                poly_ids.append(per_atom[start])
                poly_types.append(_guess_polymer_type(res))
            start = i
        c["_entity.id"], c["_entity.type"] = ids, types
        if "_entity_poly.entity_id" not in c:
            c["_entity_poly.entity_id"], c["_entity_poly.type"] = poly_ids, poly_types


def _chain_types(c: Mapping[str, list[str]]) -> dict[str, str]:
    """Return the chain type of every ``_struct_asym`` chain."""
    poly = dict(
        zip(
            c.get("_entity_poly.entity_id", []),
            c.get("_entity_poly.type", []),
            strict=True,
        )
    )
    entity = {
        e: poly.get(e) or t
        for e, t in zip(c.get("_entity.id", []), c.get("_entity.type", []), strict=True)
    }
    return {
        a: entity.get(e, "?")
        for a, e in zip(c["_struct_asym.id"], c["_struct_asym.entity_id"], strict=True)
    }


def _selected_atoms(
    c: Mapping[str, list[str]], chain_type: Mapping[str, str]
) -> list[int]:
    """Return the atom rows of the first model, waters dropped, altlocs resolved."""
    n = len(c.get("_atom_site.id", c.get("_atom_site.Cartn_x", [])))
    if n == 0:
        message = "The mmCIF has no atoms."
        raise TemplateError(message)
    model = c.get("_atom_site.pdbx_PDB_model_num", ["1"] * n)
    asym = c["_atom_site.label_asym_id"]
    seq = c["_atom_site.label_seq_id"]
    auth = c.get("_atom_site.auth_seq_id", seq)
    ins = c.get("_atom_site.pdbx_PDB_ins_code", ["?"] * n)
    alt = c.get("_atom_site.label_alt_id", ["."] * n)
    names = c["_atom_site.label_atom_id"]
    comp = c["_atom_site.label_comp_id"]
    occupancy = [_float(x) for x in c.get("_atom_site.occupancy", ["1"] * n)]
    rows = [
        i for i in range(n) if model[i] == model[0] and chain_type.get(asym[i]) != WATER
    ]
    keep: list[int] = []
    start = 0
    for k in range(1, len(rows) + 1):
        a, b = rows[start], rows[k] if k < len(rows) else None
        if b is not None and (asym[a], seq[a], auth[a], ins[a]) == (
            asym[b],
            seq[b],
            auth[b],
            ins[b],
        ):
            continue
        group = rows[start:k]
        start = k
        keep += _resolve_altlocs(group, alt, names, comp, occupancy)
    return keep


def _resolve_altlocs(
    group: list[int],
    alt: Sequence[str],
    names: Sequence[str],
    comp: Sequence[str],
    occupancy: Sequence[float],
) -> list[int]:
    """Return the atoms of one residue that stay once alternative locations go.

    The best location has the highest mean occupancy (first on ties). Residues
    whose locations differ in type keep the best location only. Otherwise each run
    of consecutive same-name atoms keeps one atom: the best location's when every
    atom of the residue has a location, else the highest occupancy (first on ties).
    """
    alts = list(dict.fromkeys(alt[i] for i in group if alt[i] not in _NO_ALTLOC))
    if not alts:
        return group
    mean = {a: np.mean([occupancy[i] for i in group if alt[i] == a]) for a in alts}
    best = max(alts, key=lambda a: mean[a])
    if len({comp[i] for i in group}) > 1:
        return [i for i in group if alt[i] == best or alt[i] in _NO_ALTLOC]
    every_atom = all(alt[i] not in _NO_ALTLOC for i in group)
    keep = []
    j = 0
    while j < len(group):
        k = j
        while k + 1 < len(group) and names[group[k + 1]] == names[group[j]]:
            k += 1
        run = group[j : k + 1]
        j = k + 1
        plain = [i for i in run if alt[i] in _NO_ALTLOC]
        if len(run) == 1:
            keep += run
        elif plain:
            keep += plain
        elif every_atom:
            keep.append(next((i for i in run if alt[i] == best), run[0]))
        else:
            keep.append(max(run, key=lambda i: occupancy[i]))
    return keep


def _float(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return 1.0


@dataclasses.dataclass(frozen=True)
class TemplateChain:
    """One template chain: residue names (unresolved too) and atoms per residue."""

    name: str
    release_date: datetime.date
    res_names: list[str]
    atoms: list[dict[str, np.ndarray]]

    def one_letter_sequence(self) -> str:
        """Return the chain's one-letter sequence ('X' for unknown residues)."""
        return "".join(residue_names.one_letter(n, "X") for n in self.res_names)


def _scheme(c: Mapping[str, list[str]], keep: list[int]) -> dict[str, list[str]]:
    """Return the ``_pdbx_poly_seq_scheme`` columns, built when the mmCIF lacks them."""
    columns = ("asym_id", "pdb_seq_num", "pdb_ins_code", "seq_id", "mon_id")
    if all(f"_pdbx_poly_seq_scheme.{k}" in c for k in (*columns, "pdb_strand_id")):
        return {k: list(c[f"_pdbx_poly_seq_scheme.{k}"]) for k in columns}
    asym = c["_atom_site.label_asym_id"]
    seq = c["_atom_site.label_seq_id"]
    auth = c.get("_atom_site.auth_seq_id", seq)
    ins = c.get("_atom_site.pdbx_PDB_ins_code", ["?"] * len(asym))
    comp = c["_atom_site.label_comp_id"]
    entity_type = dict(zip(c["_entity.id"], c["_entity.type"], strict=True))
    entity_of = dict(
        zip(c["_struct_asym.id"], c["_struct_asym.entity_id"], strict=True)
    )
    starts = [
        i
        for j, i in enumerate(keep)
        if j == 0
        or (asym[i], seq[i], auth[i], comp[i], ins[i])
        != (
            asym[keep[j - 1]],
            seq[keep[j - 1]],
            auth[keep[j - 1]],
            comp[keep[j - 1]],
            ins[keep[j - 1]],
        )
    ]
    polymer = [i for i in starts if entity_type.get(entity_of.get(asym[i])) == _POLYMER]
    out: dict[str, list[str]] = {k: [] for k in columns}
    if all(f"_entity_poly_seq.{k}" in c for k in ("entity_id", "num", "mon_id")):
        to_auth = {seq[i]: auth[i] for i in polymer}
        to_ins = {seq[i]: ins[i] for i in polymer}
        for chain_id, entity_id in zip(
            c["_struct_asym.id"], c["_struct_asym.entity_id"], strict=True
        ):
            for e, num, mon in zip(
                c["_entity_poly_seq.entity_id"],
                c["_entity_poly_seq.num"],
                c["_entity_poly_seq.mon_id"],
                strict=True,
            ):
                if e == entity_id:
                    out["asym_id"].append(chain_id)
                    out["pdb_seq_num"].append(to_auth.get(num, "."))
                    out["pdb_ins_code"].append(to_ins.get(num, "."))
                    out["seq_id"].append(num)
                    out["mon_id"].append(mon)
        return out
    for i in polymer:
        out["asym_id"].append(asym[i])
        out["pdb_seq_num"].append(auth[i])
        out["pdb_ins_code"].append(ins[i])
        out["seq_id"].append(seq[i])
        out["mon_id"].append(comp[i])
    return out


def read_template(mmcif: str) -> TemplateChain:
    """Return the single polymer chain of a template mmCIF."""
    c = cif.parse(mmcif)
    _complete_tables(c)
    chain_type = _chain_types(c)
    keep = _selected_atoms(c, chain_type)
    scheme = _scheme(c, keep)
    asym = c["_atom_site.label_asym_id"]
    seq = c["_atom_site.label_seq_id"]
    auth = c.get("_atom_site.auth_seq_id", seq)
    comp = c["_atom_site.label_comp_id"]
    ins = c.get("_atom_site.pdbx_PDB_ins_code", ["?"] * len(asym))
    present = {(asym[i], seq[i], comp[i]) for i in keep}
    # one residue per (chain, seq_id): the type the atoms have, else the first
    rows: list[int] = []
    by_position: dict[tuple[str, str], list[int]] = {}
    for r, key in enumerate(zip(scheme["asym_id"], scheme["seq_id"], strict=True)):
        by_position.setdefault(key, []).append(r)
    for (chain_id, seq_id), members in by_position.items():
        chosen = [
            r for r in members if (chain_id, seq_id, scheme["mon_id"][r]) in present
        ]
        rows.append((chosen or members)[0])
    rows.sort()
    polymer_chains = list(dict.fromkeys(scheme["asym_id"][r] for r in rows))
    if len(polymer_chains) != 1:
        message = "The structure must be filtered to a single chain."
        raise TemplateError(message)
    (chain_id,) = polymer_chains
    entry = c.get("_entry.id")
    name = entry[0] if entry else c["data_"][0]
    dates = c.get("_pdbx_audit_revision_history.revision_date")
    if not dates:
        message = "The structure must have a release date."
        raise TemplateError(message)
    release_date = datetime.date.fromisoformat(min(dates))
    ins_code = [("?" if x == "." else x) for x in scheme["pdb_ins_code"]]
    residue_of = {
        (
            scheme["asym_id"][r],
            scheme["pdb_seq_num"][r],
            scheme["mon_id"][r],
            ins_code[r],
        ): j
        for j, r in enumerate(rows)
    }
    res_names = [
        "MET" if scheme["mon_id"][r] == "MSE" else scheme["mon_id"][r] for r in rows
    ]
    atoms: list[dict[str, np.ndarray]] = [{} for _ in rows]
    xyz = np.array(
        [c["_atom_site.Cartn_x"], c["_atom_site.Cartn_y"], c["_atom_site.Cartn_z"]],
        dtype=np.float32,
    ).T
    names = c["_atom_site.label_atom_id"]
    for i in keep:
        if asym[i] != chain_id:
            continue
        key = (asym[i], auth[i], comp[i], "?" if ins[i] == "." else ins[i])
        if key not in residue_of:
            message = f"Atom of residue {key} is not in the polymer sequence."
            raise TemplateError(message)
        j = residue_of[key]
        name = names[i]
        if res_names[j] == "MET" and name == "SE":
            name = "SD"
        atoms[j][name] = xyz[i]
    for j, res_name in enumerate(res_names):
        _fix_arginine(atoms[j], res_name)
    return TemplateChain(name, release_date, res_names, atoms)


def _fix_arginine(atoms: dict[str, np.ndarray], res_name: str) -> None:
    if res_name != "ARG" or not {"CD", "NH1", "NH2"} <= atoms.keys():
        return
    d1 = np.sum(np.square(atoms["NH1"] - atoms["CD"]))
    d2 = np.sum(np.square(atoms["NH2"] - atoms["CD"]))
    if d1 > d2:
        swapped = {_ARG_SWAPS.get(k, k): v for k, v in atoms.items()}
        atoms.clear()
        atoms.update(swapped)


def template_hit(
    template: Template, query_length: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return aatype, dense positions and dense mask of one template (query frame)."""
    chain = read_template(template.mmcif)
    sequence = chain.one_letter_sequence()
    positions = np.zeros((query_length, len(atom_types.ATOM37), 3), dtype=np.float32)
    mask = np.zeros((query_length, len(atom_types.ATOM37)), dtype=np.int32)
    letters = ["-"] * query_length
    for query_index, template_index in template.query_to_template_map.items():
        positions[query_index] = 0.0
        mask[query_index] = 0
        for name, xyz in chain.atoms[template_index].items():
            slot = atom_types.ATOM37_ORDER.get(name)
            if slot is not None:
                positions[query_index, slot] = xyz
                mask[query_index, slot] = 1
        letters[query_index] = sequence[template_index]
    aatype = np.array(
        [_ONE_LETTER_TO_INT[_STANDARDISED.get(x, x)] for x in letters], dtype=np.int32
    )
    dense = _DENSE_TO_ATOM37[aatype]
    dense_mask = np.take_along_axis(mask, dense, axis=1)
    dense_positions = np.take_along_axis(positions, dense[..., None], axis=1)
    dense_positions = dense_positions * dense_mask[..., None].astype(np.float32)
    return aatype, dense_positions.astype(np.float32), dense_mask


def _chain_templates(
    templates: Sequence[Template] | None, query_length: int, max_templates: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hits = [template_hit(t, query_length) for t in (templates or ())][:max_templates]
    if not hits:
        return _empty(query_length)
    return tuple(np.stack(parts, axis=0) for parts in zip(*hits, strict=True))  # pyright: ignore[reportReturnType]


def _empty(length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.zeros((1, length), dtype=np.int32),
        np.zeros((1, length, _DENSE, 3), dtype=np.float32),
        np.zeros((1, length, _DENSE), dtype=np.int32),
    )


def template_features(
    all_tokens: AtomLayout,
    standard_token_idxs: np.ndarray,
    padding: PaddingShapes,
    query: FoldInput,
    max_templates: int = MAX_TEMPLATES,
) -> dict[str, np.ndarray]:
    """Return template_aatype, template_atom_positions and template_atom_mask."""
    inputs = {chain.id: chain for chain in query.chains}
    seen: dict[str, int] = {}
    cache: dict[tuple[bool, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    per_chain = []
    chain_ids = list(dict.fromkeys(all_tokens.chain_id))
    for chain_id in chain_ids:
        in_chain = all_tokens.chain_id == chain_id
        chain_type = all_tokens.chain_type[in_chain][0]  # pyright: ignore[reportOptionalSubscript]
        sequence = ",".join(all_tokens.res_name[in_chain])  # pyright: ignore[reportOptionalSubscript]
        num_tokens = int(in_chain.sum())
        skip = chain_type != PROTEIN_CHAIN or num_tokens <= MAX_TOKENS_WITHOUT_TEMPLATES
        entity = seen.get(sequence, len(seen) + 1)
        if (skip, entity) not in cache:
            if skip:
                cache[skip, entity] = _empty(num_tokens)
            else:
                source = inputs[chain_id]
                length = len(source.sequence)  # pyright: ignore[reportAttributeAccessIssue]
                cache[skip, entity] = _chain_templates(
                    source.templates,  # pyright: ignore[reportAttributeAccessIssue]
                    length,
                    max_templates,
                )
        seen[sequence] = entity
        aatype, positions, mask = cache[skip, entity]
        per_chain.append(
            (
                pad_to(aatype, (max_templates, None)),
                pad_to(positions, (max_templates, None, None, None)),
                pad_to(mask, (max_templates, None, None)),
            )
        )
    aatype, positions, mask = (
        np.concatenate(parts, axis=1)[:max_templates, standard_token_idxs, ...]
        for parts in zip(*per_chain, strict=True)
    )
    n = padding.num_tokens
    return {
        "template_aatype": pad_to(aatype, (None, n)),
        "template_atom_positions": pad_to(positions, (None, n, None, None)),
        "template_atom_mask": pad_to(mask.astype(bool), (None, n, None)),
    }
