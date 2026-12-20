"""Reading a backbone and writing designs, with FoldJet's native structure reader (no biotite, no gemmi)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

_ONE_TO_THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}  # fmt: skip


def read_backbone(path: str | Path, chain: str | None = None) -> tuple[np.ndarray, str]:
    """``([L, 3, 3] N / CA / C coordinates of one chain (NaN where an atom is missing), its sequence)``."""
    from foldjet.design.structure import _backbone_atoms, _is_protein, _residue_codes, _THREE_TO_ONE, read_atoms  # noqa: PLC0415

    atoms = read_atoms(path)
    atoms = atoms[atoms.occupancy > 0]
    if chain is not None:
        atoms = atoms[atoms.chain_id == chain]
    elif len(atoms):
        atoms = atoms[atoms.chain_id == atoms.chain_id[0]]  # the first chain: ESM3 here takes one
    protein = _is_protein(atoms)
    ca = np.flatnonzero(protein & (atoms.atom_name == "CA"))
    if len(ca) == 0:
        message = f"{path}: no protein residue with a CA atom" + (f" in chain {chain}" if chain else "")
        raise ValueError(message)
    codes = _residue_codes(atoms)
    row = np.full(int(codes.max()) + 1, -1, np.int64)
    row[codes[ca]] = np.arange(len(ca))
    backbone, present = _backbone_atoms(atoms, protein, row, codes)
    coords = backbone[:, :3].copy()
    coords[~present[:, :3].all(1)] = np.nan
    sequence = "".join(_THREE_TO_ONE.get(name, "X") for name in atoms.res_name[ca])
    return coords, sequence


def pdb_text(backbone: np.ndarray, sequence: str, plddt: np.ndarray | None, *, chain: str = "A") -> str:
    """PDB records of ``[L, 4, 3]`` N / CA / C / O with pLDDT (0..1 scaled to 0..100) as the B-factor."""
    lines = []
    serial = 1
    for index in range(backbone.shape[0]):
        residue = _ONE_TO_THREE.get(sequence[index] if index < len(sequence) else "X", "UNK")
        bfactor = 100.0 * float(plddt[index]) if plddt is not None else 0.0
        for atom, element, xyz in zip(("N", "CA", "C", "O"), "NCCO", backbone[index], strict=True):
            name = " " + atom.ljust(3)
            if not np.isfinite(xyz).all():
                continue
            lines.append(
                f"ATOM  {serial % 100000:5d} {name} {residue:>3s} {chain}{(index + 1) % 10000:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.0:6.2f}{bfactor:6.2f}          {element:>2s}"
            )
            serial += 1
    lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"
