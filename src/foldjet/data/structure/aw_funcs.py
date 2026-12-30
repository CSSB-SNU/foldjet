"""Small structure functions behind atomworks names RFD4 calls (ids, encodings, terminal-oxygen mask, polymerisation atoms)."""

from __future__ import annotations

from typing import Any

import numpy as np

from foldjet.data.structure import _aw_constants as K
from foldjet.data.structure.tokens import (
    get_token_count,
    get_token_starts,
    spread_token_wise,
)


def get_annotation(array: Any, name: str, default: Any = None) -> Any:
    return (
        array.get_annotation(name)
        if name in array.get_annotation_categories()
        else default
    )


def add_global_token_id_annotation(array: Any) -> Any:
    ids = np.arange(get_token_count(array), dtype=np.uint32)
    array.set_annotation("token_id", spread_token_wise(array, ids))
    return array


def add_global_atom_id_annotation(array: Any) -> Any:
    array.set_annotation("atom_id", np.arange(len(array), dtype=np.uint32))
    return array


def _tight(a: np.ndarray) -> np.ndarray:
    return a.astype(f"<U{max(1, int(np.char.str_len(a).max()))}") if len(a) else a


def add_iid_annotations(array: Any, overwrite: bool = True) -> Any:
    """``chain_iid`` / ``pn_unit_iid`` / ``molecule_iid``: ids joined with ``transformation_id``."""
    cats = array.get_annotation_categories()
    if "transformation_id" not in cats:
        message = "transformation_id annotation required for instance IDs."
        raise ValueError(message)
    trans = array.transformation_id
    if overwrite or "chain_iid" not in cats:
        array.set_annotation(
            "chain_iid",
            _tight(
                np.char.add(
                    np.char.add(array.chain_id.astype(str), "_"), trans.astype(str)
                )
            ),
        )
    if "pn_unit_id" in cats and (overwrite or "pn_unit_iid" not in cats):
        temp = np.char.add(
            np.char.add(array.pn_unit_id.astype(str), "_"), trans.astype(str)
        )
        final = np.full(len(array), "", dtype=object)
        for iid in np.unique(temp):
            mask = temp == iid
            first = np.flatnonzero(mask)[0]
            tid = trans[first]
            final[mask] = ",".join(
                f"{u}_{tid}" for u in str(array.pn_unit_id[first]).split(",")
            )
        array.set_annotation("pn_unit_iid", _tight(final.astype(str)))
    if "molecule_id" in cats and (overwrite or "molecule_iid" not in cats):
        joined = np.char.add(array.molecule_id.astype(str), trans.astype(str))
        _, inverse = np.unique(joined, return_inverse=True)
        array.set_annotation("molecule_iid", inverse.astype(np.int16))
    return array


def _encode_atom_names_like_af3(atom_names: np.ndarray) -> np.ndarray:
    """Atom names as 4 characters shifted to 0..64 (``uint8``, shape ``(n, 4)``)."""
    if len(atom_names) == 0:
        return np.empty((0, 4), dtype=np.uint8)
    names = np.char.upper(atom_names).astype("|S4")
    names = np.char.ljust(names, width=4, fillchar=" ")
    return names.view(np.uint8).reshape(-1, 4) - 32


def polymer_terminal_oxygen_mask(array: Any) -> np.ndarray:
    """OXT (protein) / OP3 (nucleic) atoms of chains with more than one residue, not atomized."""
    from foldjet.data.structure.aw_providers import ChainTypeInfo

    chain = get_annotation(array, "chain_iid", array.chain_id)
    chains, counts = np.unique(chain[array.get_residue_starts()], return_counts=True)
    multiple = np.isin(chain, chains[counts > 1])
    atomized = get_annotation(array, "atomize", np.zeros(len(array), bool))
    terminal = (
        (array.atom_name == "OXT") & np.isin(array.chain_type, ChainTypeInfo.PROTEINS)
    ) | (
        (array.atom_name == "OP3")
        & np.isin(array.chain_type, ChainTypeInfo.NUCLEIC_ACIDS)
    )
    return terminal & multiple & ~atomized


def _atom_token_name(array: Any, atomize_token: str | None, index: int) -> Any:
    if atomize_token is not None:
        return atomize_token
    if "atomic_number" in array.get_annotation_categories():
        return array.atomic_number[index]
    return K.ELEMENT_NAME_TO_ATOMIC_NUMBER[array.element[index].upper()]


def atom_array_to_encoded_resnames(
    array: Any,
    encoding: Any,
    atomize_token: str | None = None,
    res_names: np.ndarray | None = None,
) -> np.ndarray:
    """Token-level integer codes of the residue names, spread to atoms (``token_id`` required)."""
    if "atomize" not in array.get_annotation_categories():
        message = "Atomize annotation is required for encoding"
        raise AssertionError(message)
    starts = get_token_starts(array)
    names = (array.res_name if res_names is None else res_names)[starts]
    coded = np.empty(len(starts), dtype=int)
    for i, start in enumerate(starts):
        if array.atomize[start]:
            token, is_atom = _atom_token_name(array, atomize_token, start), True
        else:
            token, is_atom = names[i], False
        if token not in encoding.token_to_idx:
            token = encoding.resolve_unknown_token_name(token, is_atom)
        coded[i] = encoding.token_to_idx[token]
    return coded[array.token_id]


def get_polymerization_atoms(
    res_name: str, chain_type: Any = None
) -> tuple[str | None, str | None]:
    """Names of the two atoms that form polymer bonds for ``res_name`` (e.g. ``('C', 'N')``); see ``aw_link``."""
    from foldjet.data.structure.aw_link import polymerization_atoms

    return polymerization_atoms(str(res_name), chain_type)


def _guess_element(name: str) -> str:
    elem = "".join(c for c in name if not c.isdigit()).upper()
    if not elem:
        return ""
    if elem[0] in "CNOSH":
        return elem[0]
    if elem[:2] in K.ELEMENT_NAME_TO_ATOMIC_NUMBER:
        return elem[:2]
    if elem[0] in K.ELEMENT_NAME_TO_ATOMIC_NUMBER:
        return elem[0]
    return ""


def infer_elements(atom_names: Any) -> np.ndarray:
    """Element symbol guessed from each atom name (biotite's rule)."""
    names = atom_names if isinstance(atom_names, np.ndarray) else atom_names.atom_name
    return np.array([_guess_element(n) for n in names])


def atom_array_from_encoding(
    encoded_coord: Any,
    encoded_seq: Any,
    encoding: Any,
    chain_id: Any = "A",
    *,
    encoded_mask: Any = None,
    token_is_atom: Any = None,
    **other_annotations: Any,
) -> Any:
    """The atoms of an encoded (n_tokens, n_slots, 3) structure as an :class:`AtomArray`."""
    from foldjet.data.structure.atomarray import AtomArray

    def arr(x: Any) -> Any:
        return x.cpu().numpy() if hasattr(x, "cpu") else x

    coord, seq, token_is_atom = arr(encoded_coord), arr(encoded_seq), arr(token_is_atom)
    other = {k: arr(v) for k, v in other_annotations.items()}
    mask = ~np.isnan(coord[..., 0]) if encoded_mask is None else arr(encoded_mask)
    tokens = encoding.idx_to_token[seq]
    element = encoding.idx_to_element[seq]
    atom_name = encoding.idx_to_atom[seq]
    exists = atom_name != ""
    per_res = np.sum(exists, axis=1)
    n_res, n_atom = len(tokens), int(np.sum(per_res))
    out = AtomArray(n_atom)
    out.set_annotation("occupancy", np.asarray(mask[exists], dtype=np.float32))
    if np.sum(mask) != np.sum(out.occupancy):
        raise AssertionError
    if token_is_atom is not None:
        if token_is_atom.ndim == 1:
            token_is_atom = np.repeat(
                token_is_atom[:, np.newaxis], encoding.n_atoms_per_token, axis=1
            )
        out.set_annotation("atomize", np.asarray(token_is_atom[exists], dtype=np.bool_))
    out.coord = coord[exists]
    out.atom_name = np.vectorize(lambda x: x.strip())(atom_name[exists])
    out.element = element[exists]
    out.atomic_number = np.vectorize(K.ELEMENT_NAME_TO_ATOMIC_NUMBER.get)(out.element)
    out.res_name = np.repeat(tokens, per_res)
    out.res_id = np.repeat(np.arange(1, n_res + 1), per_res)
    out.atom_id = np.arange(n_atom)
    out.chain_id = (
        np.repeat(np.array(chain_id), n_atom)
        if np.isscalar(chain_id)
        else np.repeat(chain_id, per_res)
    )
    chains, per_chain = np.unique(out.chain_id, return_counts=True)
    for name, value in other.items():
        if np.isscalar(value):
            continue  # upstream computes a repeated array here but never stores it
        if value.shape[0] == n_atom:
            out.set_annotation(name, value)
        elif value.shape[0] == n_res:
            out.set_annotation(name, np.repeat(value, per_res))
        elif value.shape[0] == len(chains):
            out.set_annotation(name, np.repeat(value, per_chain))
        else:
            message = f"Annotation `{name}` has incorrect shape: {value.shape}. Expected [n_atom] ({n_atom}) or [n_res] ({n_res})."
            raise ValueError(message)
    return out


def _templates() -> dict[str, dict]:
    global _TEMPLATES  # noqa: PLW0603
    if _TEMPLATES is None:
        import pickle
        from pathlib import Path

        _TEMPLATES = pickle.loads(  # noqa: S301 - package data
            Path(__file__).with_name("aw_templates.pkl").read_bytes()
        )
    return _TEMPLATES


_TEMPLATES: dict[str, dict] | None = None
_PREBUILT: dict[str, Any] = {}


def get_empty_ccd_template(
    ccd_code: str,
    *,
    ccd_mirror_path: Any = None,
    hydrogen_policy: str = "remove",
    extra_field_specs: Any = None,
    **res_wise: Any,
) -> Any:
    """The CCD component ``ccd_code`` without coordinates (NaN), hydrogens removed, plus residue-wise annotations.

    Served from ``aw_templates.pkl`` (the RFD4 vocabulary); any other code raises.
    """
    from foldjet.data.structure.atomarray import AtomArray, BondList

    if hydrogen_policy != "remove" or extra_field_specs:
        message = "native CCD templates: only hydrogen_policy='remove' without extra field specs"
        raise NotImplementedError(message)
    entry = _templates().get(ccd_code)
    if entry is None:
        message = f"no native CCD template for {ccd_code!r} (aw_templates.pkl holds the RFD4 vocabulary)"
        raise NotImplementedError(message)
    out = _PREBUILT.get(ccd_code)
    if out is None:
        out = AtomArray(entry["n"])
        out.coord = entry["coord"]
        for name, value in entry["annot"].items():
            out.set_annotation(name, value.copy())
        if entry["bonds"] is not None:
            out.bonds = BondList(entry["n"], entry["bonds"].copy())
        _PREBUILT[ccd_code] = out
    out = out.copy()
    for name, value in res_wise.items():
        if value is not None:
            out.set_annotation(name, np.full(entry["n"], value))
    return out


def remove_protein_terminal_oxygen(array: Any) -> Any:
    return array[~(polymer_terminal_oxygen_mask(array) & (array.atom_name == "OXT"))]


def remove_nucleic_acid_terminal_oxygen(array: Any) -> Any:
    return array[~(polymer_terminal_oxygen_mask(array) & (array.atom_name == "OP3"))]


def default_annotations_and_conditions_from_registry(
    array: Any, annotations: Any
) -> Any:
    """``array`` as an AtomArrayPlus with each named annotation generated (a failing one is skipped with a warning)."""
    import warnings

    from foldjet.data.structure.aw_annotator import ensure_annotations
    from foldjet.data.structure.plus import as_atom_array_plus

    array = as_atom_array_plus(array)
    names = tuple(sorted(annotations))
    # the generated columns depend on the residue (atoms, chain-level values), not on its numbering: cached per layout
    skip = {
        "res_id",
        "token_id",
        "atom_id",
        "original_global_index",
        "ins_code",
        "label_seq_id",
    }
    cats = array.get_annotation_categories()
    key = (
        tuple(array.atom_name.tolist()),
        names,
        tuple(
            (k, array.get_annotation(k)[0].item() if len(array) else None)
            for k in cats
            if k not in skip and array.get_annotation(k).ndim == 1
        ),
    )
    hit = _DEFAULTS_CACHE.get(key)
    if hit is not None:
        for name, col in hit.items():
            array.set_annotation(name, col.copy())
        return array
    before = set(cats)
    for name in names:
        try:
            ensure_annotations(array, name)
        except ValueError as e:
            warnings.warn(
                f"Failed to generate annotation '{name}': {e}; skipping.", stacklevel=2
            )
    _DEFAULTS_CACHE[key] = {
        n: array.get_annotation(n).copy()
        for n in array.get_annotation_categories()
        if n not in before
    }
    return array


_DEFAULTS_CACHE: dict = {}


def _fill_missing_standard(arrays: list[Any]) -> list[Any]:
    from foldjet.data.structure.plus import STANDARD_ANNOTATIONS

    present = set().union(*(set(a.get_annotation_categories()) for a in arrays))
    filled = []
    copied: dict[int, Any] = {}
    for a in arrays:  # a piece repeated in the list is copied once
        if id(a) not in copied:
            cats = set(a.get_annotation_categories())
            need = any(
                not (names := present.intersection((c.full_name, *c.aliases))) <= set()
                and not names <= cats
                for c in STANDARD_ANNOTATIONS
                if c.n_body == 1
            )
            copied[id(a)] = a.copy() if need else a
        filled.append(copied[id(a)])
    for cls in STANDARD_ANNOTATIONS:
        if cls.n_body != 1:
            continue
        names = present.intersection((cls.full_name, *cls.aliases))
        if not names:
            continue
        for a in {id(x): x for x in filled}.values():
            if names <= set(a.get_annotation_categories()):
                continue  # already carries every name: the value would be set to itself
            value = cls.annotation(a, default="generate")
            for alias in names - {cls.full_name}:
                a.set_annotation(alias, value)
            cls.set_annotation(a, value)
    return filled


def concatenate_atom_array_plus(
    arrays: list[Any],
    *,
    on_annotation_mismatch_policy: str = "raise",
    fill_missing_standard_annotations: bool = False,
) -> Any:
    """Concatenate arrays as an AtomArrayPlus; annotations not on every array raise / warn / are dropped."""
    import warnings

    from foldjet.data.structure.atomarray import concatenate
    from foldjet.data.structure.plus import as_atom_array_plus

    if on_annotation_mismatch_policy not in {"raise", "warn", "drop"}:
        message = (
            f"Invalid on_annotation_mismatch_policy {on_annotation_mismatch_policy!r}"
        )
        raise ValueError(message)
    plus = [as_atom_array_plus(a) for a in arrays]
    if fill_missing_standard_annotations:
        plus = _fill_missing_standard(plus)
    cats = [list(a.get_annotation_categories()) for a in plus]
    common = set.intersection(*(set(c) for c in cats))
    mismatched = set().union(*(set(c) for c in cats)) - common
    if mismatched:
        text = f"Annotation mismatch across inputs: 1D annotations {sorted(mismatched)}"
        if on_annotation_mismatch_policy == "raise":
            raise ValueError(text)
        if on_annotation_mismatch_policy == "warn":
            warnings.warn(f"{text}; dropping them.", UserWarning, stacklevel=2)
        trimmed = []
        for a in plus:
            b = a.copy()
            for name in set(b.get_annotation_categories()) - common:
                b.del_annotation(name)
            trimmed.append(b)
        plus = trimmed
    out = as_atom_array_plus(concatenate(plus))
    merged: dict[str, np.ndarray] = {}
    for a in plus:
        for name, value in a._system.items():
            if name in merged and not np.array_equal(merged[name], value):
                message = f"Cannot concatenate conflicting system annotation '{name}'."
                raise ValueError(message)
            merged[name] = np.copy(value)
    out._system.update(merged)
    return out


def concatenate_any(
    arrays: list[Any],
    *,
    on_annotation_mismatch_policy: str = "raise",
    fill_missing_standard_annotations: bool = False,
) -> Any:
    if not arrays:
        message = "Input list is empty."
        raise ValueError(message)
    from foldjet.data.structure.atomarray import concatenate
    from foldjet.data.structure.plus import AtomArrayPlus

    if any(isinstance(a, AtomArrayPlus) for a in arrays):
        return concatenate_atom_array_plus(
            arrays,
            on_annotation_mismatch_policy=on_annotation_mismatch_policy,
            fill_missing_standard_annotations=fill_missing_standard_annotations,
        )
    return concatenate(arrays)


def insert_atoms(
    arr: Any,
    new_atoms: Any,
    insert_positions: Any,
    *,
    on_annotation_mismatch_policy: str = "raise",
    fill_missing_standard_annotations: bool = False,
) -> Any:
    """Insert ``new_atoms`` (list of arrays or one block) before ``insert_positions`` of ``arr``."""
    if not isinstance(new_atoms, list) and not hasattr(new_atoms, "coord"):
        message = "new_atoms must be a list of atoms/arrays or an AtomArray block"
        raise TypeError(message)
    positions = np.asarray(insert_positions)
    if positions.ndim != 1 or positions.size != len(new_atoms):
        message = "insert_positions must be one-dimensional with one entry per list item or block atom"
        raise ValueError(message)
    if np.any((positions < 0) | (positions > len(arr))):
        message = "insert_positions must be between 0 and len(arr), inclusive"
        raise ValueError(message)
    positions = positions.astype(np.intp, copy=False)
    if isinstance(new_atoms, list):
        positions = np.repeat(positions, [len(a) for a in new_atoms])
        arrays = [arr, *new_atoms]
    else:
        arrays = [arr, new_atoms]
    whole = concatenate_any(
        arrays,
        on_annotation_mismatch_policy=on_annotation_mismatch_policy,
        fill_missing_standard_annotations=fill_missing_standard_annotations,
    )
    slots = np.concatenate((2 * np.arange(len(arr)) + 1, 2 * positions))
    return whole[np.argsort(slots, kind="stable")]


@__import__("functools").lru_cache(maxsize=4096)
def _ccd_atom_order(code: str) -> tuple[str, ...]:
    from foldjet.data.structure.aw_ccd import ccd_index

    block = ccd_index().block(code)
    return tuple(block.strings("chem_comp_atom", "atom_id"))


def residue_layouts(
    atoms: Any, extra: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(starts, layout per residue, first residue per layout)``: residues share a layout when their component code, atom-name
    sequence (and ``extra``, one integer per residue) are equal.  Layouts are numbered by first occurrence; a hash groups the
    residues and an exact comparison of every atom name confirms it (a collision falls back to an exact grouping).
    """
    starts = atoms.get_residue_starts(add_exclusive_stop=True)
    n_res = len(starts) - 1
    if n_res == 0:
        return starts, np.zeros(0, np.int64), np.zeros(0, np.int64)
    sizes = np.diff(starts)
    first = starts[:-1]
    names = atoms.atom_name
    _, nid = np.unique(names, return_inverse=True)
    offs = np.arange(len(names)) - np.repeat(first, sizes)
    with np.errstate(over="ignore"):
        power = np.cumprod(np.full(int(sizes.max()), 0x9E3779B97F4A7C15, np.uint64))
        h = np.add.reduceat((nid.astype(np.uint64) + 1) * power[offs], first)
    cols = [
        np.unique(atoms.res_name[first], return_inverse=True)[1],
        sizes,
        h.view(np.int64),
    ]
    if extra is not None:
        cols.append(np.asarray(extra, np.int64))
    _, idx, inv = np.unique(
        np.stack(cols, axis=1), axis=0, return_index=True, return_inverse=True
    )
    inv = inv.reshape(-1)
    rank = np.empty(len(idx), np.int64)
    rank[np.argsort(idx, kind="stable")] = np.arange(
        len(idx)
    )  # number layouts by first occurrence
    layout = rank[inv]
    rep = np.sort(idx)
    expect = nid[np.repeat(starts[:-1][rep][layout], sizes) + offs]
    if not np.array_equal(expect, nid):  # hash collision: exact grouping
        seen: dict[tuple, int] = {}
        key_cols = [c.tolist() for c in cols[:1] + cols[3:]]
        rows = [
            (*(c[r] for c in key_cols), tuple(nid[starts[r] : starts[r + 1]].tolist()))
            for r in range(n_res)
        ]
        layout = np.array([seen.setdefault(k, len(seen)) for k in rows], np.int64)
        rep = np.array(
            [next(r for r in range(n_res) if layout[r] == g) for g in range(len(seen))],
            np.int64,
        )
    return starts, layout, rep


def standardize_order(atoms: Any) -> np.ndarray:
    """Index array reordering the atoms of each residue to the CCD atom order (extras stay last)."""
    starts, layout, rep = residue_layouts(atoms)
    out = np.empty(len(atoms), dtype=int)
    for g, r0 in enumerate(rep.tolist()):
        s0, e0 = int(starts[r0]), int(starts[r0 + 1])
        names = list(atoms.atom_name[s0:e0])
        if len(set(names)) != len(names):
            message = "Residue has duplicate atom names"
            raise ValueError(message)
        ref = {n: i for i, n in enumerate(_ccd_atom_order(str(atoms.res_name[s0])))}
        perm = np.argsort([ref.get(n, len(ref)) for n in names], kind="stable")
        members = np.flatnonzero(layout == g)
        base = starts[members][:, None]
        out[base + np.arange(e0 - s0)] = base + perm
    return out


_BOND_ORDER = {
    ("SING", "N"): 1,
    ("DOUB", "N"): 2,
    ("TRIP", "N"): 3,
    ("QUAD", "N"): 4,
    ("SING", "Y"): 5,
    ("DOUB", "Y"): 6,
    ("TRIP", "Y"): 7,
}  # biotite BondType numbering


@__import__("functools").lru_cache(maxsize=4096)
def _bonds_in_residue(code: str) -> dict[tuple[str, str], int]:
    from foldjet.data.structure.aw_ccd import ccd_index

    index = ccd_index()
    if code not in index:
        return {}
    block = index.block(code)
    if not block.has("chem_comp_bond", "atom_id_1"):
        return {}
    a1 = block.strings("chem_comp_bond", "atom_id_1")
    a2 = block.strings("chem_comp_bond", "atom_id_2")
    order = block.strings("chem_comp_bond", "value_order")
    arom = block.strings("chem_comp_bond", "pdbx_aromatic_flag")
    return {
        (x, y): _BOND_ORDER.get((o.upper(), f.upper()), 0)
        for x, y, o, f in zip(a1, a2, order, arom, strict=True)
    }


def connect_via_residue_names(
    atoms: Any, inter_residue: bool = True, custom_bond_dict: Any = None
) -> Any:
    """Bonds of each residue from the CCD (and, optionally, peptide / phosphodiester links between neighbours)."""
    from foldjet.data.structure.atomarray import BondList
    from foldjet.data.structure.aw_ccd import get_chem_comp_type

    if custom_bond_dict is not None:
        message = "custom_bond_dict is not native yet"
        raise NotImplementedError(message)
    starts = atoms.get_residue_starts(add_exclusive_stop=True)
    rows: list[tuple[int, int, int]] = []
    names = atoms.atom_name
    layouts: dict[Any, np.ndarray] = {}
    res_names = atoms.res_name
    for i in range(len(starts) - 1):
        s, e = int(starts[i]), int(starts[i + 1])
        key = (str(res_names[s]), tuple(names[s:e].tolist()))
        local_rows = layouts.get(key)
        if local_rows is None:
            where: dict[str, list[int]] = {}
            for j, nm in enumerate(key[1]):
                where.setdefault(nm, []).append(j)
            lr = [
                (a, b, bt)
                for (n1, n2), bt in _bonds_in_residue(key[0]).items()
                for a in where.get(n1, ())
                for b in where.get(n2, ())
            ]
            local_rows = layouts[key] = np.array(lr, dtype=np.int64).reshape(-1, 3)
        if len(local_rows):
            chunk = local_rows.copy()
            chunk[:, :2] += s
            rows.append(chunk)
    bonds = BondList(
        len(atoms), np.concatenate(rows) if rows else np.zeros((0, 3), np.int64)
    )
    if not inter_residue:
        return bonds
    inter: list[tuple[int, int, int]] = []
    for i in range(len(starts) - 2):
        s, n, after = int(starts[i]), int(starts[i + 1]), int(starts[i + 2])
        if (
            atoms.chain_id[n] != atoms.chain_id[s]
            or atoms.res_id[n] - atoms.res_id[s] > 1
        ):
            continue
        cur, nxt = (
            get_chem_comp_type(str(atoms.res_name[s])),
            get_chem_comp_type(str(atoms.res_name[n])),
        )
        pep = ("PEPTIDE LINKING", "L-PEPTIDE LINKING", "D-PEPTIDE LINKING")
        nuc = ("RNA LINKING", "DNA LINKING")
        if cur in pep and nxt in pep:
            c_name, n_name = "C", "N"
        elif cur in nuc and nxt in nuc:
            c_name, n_name = "O3'", "P"
        else:
            continue
        ci = s + np.flatnonzero(names[s:n] == c_name)
        ni = n + np.flatnonzero(names[n:after] == n_name)
        if len(ci) == 0 or len(ni) == 0:
            continue
        inter.append((int(ci[0]), int(ni[0]), 1))
    return bonds.merge(
        BondList(len(atoms), np.array(inter, dtype=np.int64).reshape(-1, 3))
    )


def _insert_common(arr: Any, pieces: list[Any], positions: list[int]) -> Any:
    """Insert ``pieces`` before ``positions``; only annotations every part carries survive (biotite's concatenation)."""
    from foldjet.data.structure.aw_prep import _common_concat

    pos = np.repeat(np.asarray(positions, np.intp), [len(p) for p in pieces])
    whole = _common_concat([arr, *pieces])
    slots = np.concatenate((2 * np.arange(len(arr)) + 1, 2 * pos))
    return whole[np.argsort(slots, kind="stable")]
