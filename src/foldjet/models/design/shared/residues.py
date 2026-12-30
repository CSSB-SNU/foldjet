"""The residue and atom37 tables of the design models: one owner.

Every design model that reads or writes a protein spells residues (one-letter <-> CCD code) and AlphaFold's atom37 slots. They used to be
spelled out in ten places (the structure reader, the CIF / PDB writers of the generators and of the hallucination programs, AlphaProtein Novo's
constants, ESM-3's writer, the AF2 chain reader). The residue vocabulary is :mod:`foldjet.data.constants.residue_names`; this module adds the
atom37 names and what the writers derive from them. Torch-free (the hallucination writer process imports it).
"""

from __future__ import annotations

from typing import Any

from foldjet.data.constants import residue_names

__all__ = [
    "AA_ONE",
    "AA_THREE",
    "ATOM37",
    "ATOM37_BACKBONE",
    "ATOM37_ORDER",
    "ONE_LETTER",
    "ONE_TO_THREE",
    "THREE_TO_ONE",
    "atom37_columns",
]

#: The twenty amino acids in AlphaFold's ``restypes`` order (``ARNDCQEGHILKMFPSTWYV``), one-letter and CCD code.
AA_ONE = "".join(residue_names.PROTEIN_TYPES_ONE_LETTER)
AA_THREE = tuple(residue_names.PROTEIN_TYPES)
#: One-letter -> CCD code, and back (the twenty).
ONE_TO_THREE: dict[str, str] = dict(residue_names.PROTEIN_COMMON_ONE_TO_THREE)
THREE_TO_ONE: dict[str, str] = {three: one for one, three in ONE_TO_THREE.items()}
ONE_LETTER = frozenset(ONE_TO_THREE)

#: AlphaFold's atom37 slot names.
ATOM37 = (
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD", "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3",
    "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2", "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT",
)  # fmt: skip
ATOM37_ORDER = {name: slot for slot, name in enumerate(ATOM37)}
#: atom37 slots of N, CA, C, O.
ATOM37_BACKBONE = tuple(ATOM37_ORDER[name] for name in ("N", "CA", "C", "O"))


def atom37_columns(
    positions: Any, mask: Any, res_name: Any, chain_id: Any, res_id: Any
) -> dict[str, Any]:
    """The atoms an atom37 array holds, as the columns :func:`foldjet.data.structure.build_atom_table` takes, residue by residue, slot by slot.

    ``positions`` ``[L, 37, 3]``, ``mask`` ``[L, 37]`` (truthy where an atom exists), ``res_name`` / ``chain_id`` / ``res_id`` ``[L]``. One
    implementation of "atom37 -> atom rows" for the generators' PDB writers (hallucination designs, AlphaProtein Novo); ``residue`` is each row's
    residue index, for a writer that interleaves other rows (ligands) by residue.
    """
    import numpy as np

    residue, slot = np.nonzero(
        np.asarray(mask).astype(bool)
    )  # row-major: residue by residue, ascending slot
    return {
        "residue": residue,
        "coord": np.asarray(positions, np.float32)[residue, slot].reshape(-1, 3),
        "chain_id": np.asarray(chain_id)[residue],
        "res_id": np.asarray(res_id, np.int32)[residue],
        "res_name": np.asarray(res_name)[residue],
        "atom_name": np.asarray(ATOM37)[slot],
    }
