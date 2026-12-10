"""Read a PDB / mmCIF file as ProteinMPNN / LigandMPNN inputs.

The rules are those of the original LigandMPNN ``parse_PDB`` and ``featurize``: atoms
with zero occupancy are dropped; a residue is a protein residue with a CA atom, and is
masked unless N, CA, C and O all exist; anything that is not one of the twenty amino
acids is ``X``; a repeated residue number (insertion code) shifts every later number by
one; the ligand atoms are everything that is neither protein nor water, without
hydrogens and unknown elements.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from biotite.structure import AtomArray

#: The released models' residue alphabet; index 20 is unknown.
ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

_THREE_TO_ONE = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
}

_ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La "
    "Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po "
    "At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg "
    "Cn Uut Fl Uup Lv Uus Uuo "
)
#: Element symbol (upper case) -> atomic number.
ATOMIC_NUMBER = {
    symbol.upper(): number for number, symbol in enumerate(_ELEMENTS.split(), start=1)
}

_WATER = ("HOH", "DOD", "WAT", "TIP3", "H2O")


@dataclass(frozen=True)
class Structure:
    """``length`` residues and ``atoms`` ligand atoms, as numpy arrays."""

    backbone: np.ndarray  # [length, 4, 3]: N, CA, C, O
    residue_mask: np.ndarray  # [length] bool
    residue_index: np.ndarray  # [length] int
    chain_index: np.ndarray  # [length] int
    chain_id: np.ndarray  # [length] str
    sequence: str
    ligand_coordinates: np.ndarray  # [atoms, 3]
    ligand_types: np.ndarray  # [atoms] atomic numbers


def read_atoms(path: str | Path) -> AtomArray:
    """Read the first model of a ``.pdb`` / ``.cif`` file.

    Returns a biotite ``AtomArray`` with occupancies, author chain ids and numbering.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdb":
        from biotite.structure.io import pdb  # noqa: PLC0415

        return pdb.PDBFile.read(str(path)).get_structure(
            model=1, extra_fields=["occupancy"]
        )
    if suffix in (".cif", ".mmcif"):
        from biotite.structure.io import pdbx  # noqa: PLC0415

        return pdbx.get_structure(
            pdbx.CIFFile.read(str(path)), model=1, extra_fields=["occupancy"]
        )
    message = f"{path.name}: expected a .pdb, .cif or .mmcif file"
    raise ValueError(message)


def _is_protein(atoms: AtomArray) -> np.ndarray:
    """Mark the atoms whose residue is an amino acid.

    That is one of the twenty, or has N, CA and C (ProDy's ``protein`` also takes
    modified amino acids such as MSE).
    """
    from biotite.structure import get_residue_starts  # noqa: PLC0415

    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    protein = np.zeros(len(atoms), bool)
    for begin, end in pairwise(starts):
        names = set(atoms.atom_name[begin:end])
        protein[begin:end] = (
            atoms.res_name[begin] in _THREE_TO_ONE or {"N", "CA", "C"} <= names
        )
    return protein


def read_structure(path: str | Path, chains: tuple[str, ...] = ()) -> Structure:
    """Read the residues and ligand atoms of ``path``, restricted to ``chains``."""
    atoms = read_atoms(path)
    atoms = atoms[atoms.occupancy > 0]
    if chains:
        atoms = atoms[np.isin(atoms.chain_id, chains)]
    protein = _is_protein(atoms)
    water = np.isin(atoms.res_name, _WATER)

    keys = list(zip(atoms.chain_id, atoms.res_id, atoms.ins_code, strict=True))
    ca = np.flatnonzero(protein & (atoms.atom_name == "CA"))
    if len(ca) == 0:
        message = f"{path}: no protein residue with a CA atom" + (
            f" in chains {chains}" if chains else ""
        )
        raise ValueError(message)
    row = {keys[i]: n for n, i in enumerate(ca)}

    length = len(ca)
    backbone = np.zeros((length, 4, 3), np.float32)
    present = np.zeros((length, 4), bool)
    slot = {"N": 0, "CA": 1, "C": 2, "O": 3}
    for i in np.flatnonzero(protein):
        n, k = row.get(keys[i]), slot.get(atoms.atom_name[i])
        if n is not None and k is not None:
            backbone[n, k] = atoms.coord[i]
            present[n, k] = True

    residue_index, shift, previous = np.zeros(length, np.int64), 0, None
    for n, number in enumerate(atoms.res_id[ca]):
        shift += number == previous
        residue_index[n] = number + shift
        previous = number

    chain_id = atoms.chain_id[ca].astype(str)
    order = {name: n for n, name in enumerate(dict.fromkeys(chain_id))}

    other = ~protein & ~water
    types = np.array(
        [ATOMIC_NUMBER.get(e.upper(), 0) for e in atoms.element[other]], np.int64
    )
    keep = types > 1  # no hydrogen, no unknown element
    return Structure(
        backbone=backbone,
        residue_mask=present.all(1),
        residue_index=residue_index,
        chain_index=np.array([order[c] for c in chain_id], np.int64),
        chain_id=chain_id,
        sequence="".join(_THREE_TO_ONE.get(name, "X") for name in atoms.res_name[ca]),
        ligand_coordinates=np.asarray(atoms.coord[other][keep], np.float32),
        ligand_types=types[keep],
    )


def nearest_ligand_atoms(
    structure: Structure, count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pick each residue's nearest ligand atoms from its virtual CB, nearest first.

    Returns ``(coordinates [L, count, 3], types [L, count], mask [L, count])``; empty
    slots, and every slot of a masked residue, have mask 0.
    """
    length = len(structure.sequence)
    coordinates = np.zeros((length, count, 3), np.float32)
    types = np.zeros((length, count), np.int64)
    mask = np.zeros((length, count), np.float32)
    if len(structure.ligand_types) == 0:
        return coordinates, types, mask
    n, ca, c = (structure.backbone[:, i] for i in range(3))
    b, d = ca - n, c - ca
    cb = -0.58273431 * np.cross(b, d) + 0.56802827 * b - 0.54067466 * d + ca
    taken = min(count, len(structure.ligand_types))
    for r in range(length):
        if structure.residue_mask[r]:
            distance = ((cb[r] - structure.ligand_coordinates) ** 2).sum(-1)
            nearest = np.argsort(distance, kind="stable")[:taken]
            mask[r, :taken] = 1.0
        else:
            nearest = np.arange(taken)
        coordinates[r, :taken] = structure.ligand_coordinates[nearest]
        types[r, :taken] = structure.ligand_types[nearest]
    return coordinates, types, mask
