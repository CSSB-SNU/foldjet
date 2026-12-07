"""Per-residue-type index tables of the dense atom layout, as torch tensors.

The tables themselves come from ``alphafold3.model.protein_data_processing`` in the
``foldjet-af3-data`` package (NumPy, int32); this module only exposes them as CPU
torch tensors for the dense graph.
"""

import torch
from alphafold3.model import protein_data_processing as _tables

NUM_DENSE: int = _tables.NUM_DENSE
NUM_AA: int = _tables.NUM_AA
NUM_AA_WITH_UNK_AND_GAP: int = _tables.NUM_AA_WITH_UNK_AND_GAP
NUM_RESTYPES_WITH_UNK_AND_GAP: int = _tables.NUM_RESTYPES_WITH_UNK_AND_GAP

#: [restypes, 8 rigid groups, 3 atoms] dense-slot indices of each group's frame atoms.
RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX = torch.from_numpy(
    _tables.RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX.copy()
)
#: [restypes] dense slot of the pseudo-beta atom (CB; CA for glycine; C4 / C2 for nucleotides).
RESTYPE_PSEUDOBETA_INDEX = torch.from_numpy(_tables.RESTYPE_PSEUDOBETA_INDEX.copy())
#: [restypes, NUM_DENSE] atom37 index of each dense slot of the 20 amino acids (0 elsewhere).
PROTEIN_AATYPE_DENSE_ATOM_TO_ATOM37 = torch.from_numpy(
    _tables.PROTEIN_AATYPE_DENSE_ATOM_TO_ATOM37.copy()
)
