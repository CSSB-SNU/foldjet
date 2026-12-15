"""Small structure functions behind atomworks names RFD4 calls (ids, encodings, terminal-oxygen mask, polymerisation atoms)."""

from __future__ import annotations

from typing import Any

import numpy as np

from foldjet.structure import _aw_constants as K
from foldjet.structure.tokens import get_token_count, get_token_starts, spread_token_wise


def get_annotation(array: Any, name: str, default: Any = None) -> Any:  # noqa: ANN401
    return array.get_annotation(name) if name in array.get_annotation_categories() else default


def add_global_token_id_annotation(array: Any) -> Any:  # noqa: ANN401
    ids = np.arange(get_token_count(array), dtype=np.uint32)
    array.set_annotation("token_id", spread_token_wise(array, ids))
    return array


def add_global_atom_id_annotation(array: Any) -> Any:  # noqa: ANN401
    array.set_annotation("atom_id", np.arange(len(array), dtype=np.uint32))
    return array


def _tight(a: np.ndarray) -> np.ndarray:
    return a.astype(f"<U{max(1, int(np.char.str_len(a).max()))}") if len(a) else a


def add_iid_annotations(array: Any, overwrite: bool = True) -> Any:  # noqa: ANN401, FBT001, FBT002
    """``chain_iid`` / ``pn_unit_iid`` / ``molecule_iid``: ids joined with ``transformation_id``."""
    cats = array.get_annotation_categories()
    if "transformation_id" not in cats:
        message = "transformation_id annotation required for instance IDs."
        raise ValueError(message)
    trans = array.transformation_id
    if overwrite or "chain_iid" not in cats:
        array.set_annotation("chain_iid", _tight(np.char.add(np.char.add(array.chain_id.astype(str), "_"), trans.astype(str))))
    if "pn_unit_id" in cats and (overwrite or "pn_unit_iid" not in cats):
        temp = np.char.add(np.char.add(array.pn_unit_id.astype(str), "_"), trans.astype(str))
        final = np.full(len(array), "", dtype=object)
        for iid in np.unique(temp):
            mask = temp == iid
            first = np.flatnonzero(mask)[0]
            tid = trans[first]
            final[mask] = ",".join(f"{u}_{tid}" for u in str(array.pn_unit_id[first]).split(","))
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


def polymer_terminal_oxygen_mask(array: Any) -> np.ndarray:  # noqa: ANN401
    """OXT (protein) / OP3 (nucleic) atoms of chains with more than one residue, not atomized."""
    from foldjet.structure.aw_providers import ChainTypeInfo  # noqa: PLC0415

    chain = get_annotation(array, "chain_iid", array.chain_id)
    chains, counts = np.unique(chain[array.get_residue_starts()], return_counts=True)
    multiple = np.isin(chain, chains[counts > 1])
    atomized = get_annotation(array, "atomize", np.zeros(len(array), bool))
    terminal = ((array.atom_name == "OXT") & np.isin(array.chain_type, ChainTypeInfo.PROTEINS)) | (
        (array.atom_name == "OP3") & np.isin(array.chain_type, ChainTypeInfo.NUCLEIC_ACIDS)
    )
    return terminal & multiple & ~atomized


def _atom_token_name(array: Any, atomize_token: str | None, index: int) -> Any:  # noqa: ANN401
    if atomize_token is not None:
        return atomize_token
    if "atomic_number" in array.get_annotation_categories():
        return array.atomic_number[index]
    return K.ELEMENT_NAME_TO_ATOMIC_NUMBER[array.element[index].upper()]


def atom_array_to_encoded_resnames(
    array: Any, encoding: Any, atomize_token: str | None = None, res_names: np.ndarray | None = None  # noqa: ANN401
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


def get_polymerization_atoms(res_name: str, chain_type: Any = None) -> tuple[str | None, str | None]:  # noqa: ANN401
    """Names of the two atoms that form polymer bonds for ``res_name`` (e.g. ``('C', 'N')``)."""
    from foldjet.structure.aw_ccd import get_chem_comp_type  # noqa: PLC0415

    try:
        cct = get_chem_comp_type(str(res_name))
    except KeyError:
        cct = "OTHER"  # not in the CCD (masked or custom tokens)
    canonical = K.CHEM_TYPE_POLYMERIZATION_ATOMS.get(cct)
    if canonical is None and chain_type is None:
        return None, None
    if canonical is None:
        message = f"polymerisation atoms of {res_name!r} (chem type {cct!r}) need the chain-type table; not native yet"
        raise NotImplementedError(message)
    override = K.CCD_POLYMERIZATION_ATOM_OVERRIDES.get(str(res_name).upper())
    if str(res_name) in K.STANDARD_POLYMER_RESIDUES or override is None:
        return tuple(canonical)
    return tuple(override)
