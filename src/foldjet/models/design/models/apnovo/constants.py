"""Residue and atom tables the featuriser and the output writer share (the model's own conventions: atom37 slots, 20 amino acids in ARNDCQEGHILKMFPSTWYV order)."""

from __future__ import annotations

import numpy as np

from foldjet.models.design.shared.residues import (  # noqa: F401 -- re-exported: the one owner of the tables is foldjet.models.design.shared.residues
    AA_ONE,
    AA_THREE,
    ATOM37,
    ATOM37_ORDER,
)

THREE_TO_INDEX = {n: i for i, n in enumerate(AA_THREE)}
UNK = 20

_RESIDUE_ATOMS = {
    "ALA": "C CA CB N O",
    "ARG": "C CA CB CG CD CZ N NE O NH1 NH2",
    "ASN": "C CA CB CG N ND2 O OD1",
    "ASP": "C CA CB CG N O OD1 OD2",
    "CYS": "C CA CB N O SG",
    "GLN": "C CA CB CG CD N NE2 O OE1",
    "GLU": "C CA CB CG CD N O OE1 OE2",
    "GLY": "C CA N O",
    "HIS": "C CA CB CG CD2 CE1 N ND1 NE2 O",
    "ILE": "C CA CB CG1 CG2 CD1 N O",
    "LEU": "C CA CB CG CD1 CD2 N O",
    "LYS": "C CA CB CG CD CE N NZ O",
    "MET": "C CA CB CG CE N O SD",
    "PHE": "C CA CB CG CD1 CD2 CE1 CE2 CZ N O",
    "PRO": "C CA CB CG CD N O",
    "SER": "C CA CB N O OG",
    "THR": "C CA CB CG2 N O OG1",
    "TRP": "C CA CB CG CD1 CD2 CE2 CE3 CZ2 CZ3 CH2 N NE1 O",
    "TYR": "C CA CB CG CD1 CD2 CE1 CE2 CZ N O OH",
    "VAL": "C CA CB CG1 CG2 N O",
}
#: [20, 37] which atoms each amino acid has
RESIDUE_ATOM37_MASK = np.zeros((20, 37), np.int32)
for _i, _name in enumerate(AA_THREE):
    for _atom in _RESIDUE_ATOMS[_name].split():
        RESIDUE_ATOM37_MASK[_i, ATOM37_ORDER[_atom]] = 1
BACKBONE_ATOM37_MASK = np.zeros(37, np.int32)
for _atom in ("N", "CA", "C", "O"):
    BACKBONE_ATOM37_MASK[ATOM37_ORDER[_atom]] = 1
