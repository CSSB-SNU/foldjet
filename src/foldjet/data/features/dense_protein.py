"""Per-residue-type index tables of the dense atom layout, as torch tensors.

Rows follow ``residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP``; entries are
dense-slot indices (``atom_types.DENSE_ATOM``). Rows without a definition (the
unknown types and the gap) are zero.
"""

import torch

from foldjet.data.constants import atom_types, residue_names

_VOCAB = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP

# Chi dihedrals as one bonded path from N: chi k spans path[k : k + 4].
_CHI_PATH = {
    residue_names.ARG: "CG CD NE CZ",
    residue_names.ASN: "CG OD1",
    residue_names.ASP: "CG OD1",
    residue_names.CYS: "SG",
    residue_names.GLN: "CG CD OE1",
    residue_names.GLU: "CG CD OE1",
    residue_names.HIS: "CG ND1",
    residue_names.ILE: "CG1 CD1",
    residue_names.LEU: "CG CD1",
    residue_names.LYS: "CG CD CE NZ",
    residue_names.MET: "CG SD CE",
    residue_names.PHE: "CG CD1",
    residue_names.PRO: "CG CD",
    residue_names.SER: "OG",
    residue_names.THR: "OG1",
    residue_names.TRP: "CG CD1",
    residue_names.TYR: "CG CD1",
    residue_names.VAL: "CG1",
}
_PURINES = {residue_names.A, residue_names.G, residue_names.DA, residue_names.DG}


def _rigid_group_atoms() -> torch.Tensor:
    """[restypes, 8, 3]: the three frame atoms of each rigid group.

    Group 0 is the backbone frame (C, CA, N for amino acids; C1', C3', C4' for
    nucleotides), 3 the psi group (CA, C, O), 4-7 the chi groups (the last three
    atoms of each chi dihedral). Every nucleotide takes the slots of RNA ``A``,
    as the checkpoints were trained with.
    """
    table = torch.zeros(len(_VOCAB), 8, 3, dtype=torch.int32)
    for row, code in enumerate(residue_names.PROTEIN_TYPES):
        slot = atom_types.DENSE_ATOM_ORDER[code]
        table[row, 0] = torch.tensor([slot[a] for a in ("C", "CA", "N")])
        table[row, 3] = torch.tensor([slot[a] for a in ("CA", "C", "O")])
        path = ("N", "CA", "CB", *_CHI_PATH.get(code, "").split())
        for chi in range(len(path) - 3):
            table[row, 4 + chi] = torch.tensor(
                [slot[a] for a in path[chi + 1 : chi + 4]]
            )
    slot = atom_types.DENSE_ATOM_ORDER[residue_names.A]
    frame = torch.tensor([slot[a] for a in ("C1'", "C3'", "C4'")])
    for code in residue_names.NUCLEIC_TYPES:
        table[_VOCAB.index(code), 0] = frame
    return table


def _pseudo_beta() -> torch.Tensor:
    """[restypes]: CB (CA for glycine); C4 of a purine, C2 of a pyrimidine."""
    table = torch.zeros(len(_VOCAB), dtype=torch.int32)
    for code in (*residue_names.PROTEIN_TYPES, *residue_names.NUCLEIC_TYPES):
        if code in residue_names.PROTEIN_TYPES:
            atom = "CA" if code == residue_names.GLY else "CB"
        else:
            atom = "C4" if code in _PURINES else "C2"
        table[_VOCAB.index(code)] = atom_types.DENSE_ATOM_ORDER[code][atom]
    return table


#: [restypes, 8 rigid groups, 3 atoms] dense-slot indices of each group's frame atoms.
RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX = _rigid_group_atoms()
#: [restypes] dense slot of the pseudo-beta atom (CB; CA for glycine; C4 / C2 for nucleotides).
RESTYPE_PSEUDOBETA_INDEX = _pseudo_beta()
