"""Read a PDB / mmCIF file as ProteinMPNN / LigandMPNN inputs.

The rules are those of the original LigandMPNN ``parse_PDB`` and ``featurize``: atoms
with zero occupancy are dropped; a residue is a protein residue with a CA atom, and is
masked unless N, CA, C and O all exist; anything that is not one of the twenty amino
acids is ``X``; a repeated residue number (insertion code) shifts every later number by
one; the ligand atoms are everything that is neither protein nor water, without
hydrogens and unknown elements.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from foldjet.design.connector import BUCKET, pad_to

if TYPE_CHECKING:
    from foldjet.structure import AtomTable

__all__ = [
    "ALPHABET",
    "ATOMIC_NUMBER",
    "BUCKET",
    "Structure",
    "bucketed",
    "build_atom_table",
    "nearest_ligand_atoms",
    "read_atoms",
    "read_structure",
]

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

#: The twenty, as an array ``np.isin`` can take.
_STANDARD_RESIDUES = np.array(sorted(_THREE_TO_ONE))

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


def bucketed(structure: Structure, multiple: int = BUCKET) -> Structure:
    """``structure`` with its residues padded up to a whole multiple of ``multiple``.

    The design bucket (:data:`foldjet.design.connector.BUCKET`, 64) is the package's
    one answer to "what lengths do the kernels see", so the sequence paths pad to it
    as the folding and the hallucination paths do: a run of 68 residues and a run of
    120 reach the same launch configurations and the same captured graph.

    The padded residues are masked off (``residue_mask`` false) and put in a chain of
    their own, which is exactly what MPNN already does with a residue whose backbone
    is incomplete: the neighbour search sorts a masked residue behind every real one,
    so as long as the real residues outnumber ``k_neighbors`` every real position
    keeps the neighbour list, the features and therefore the residue it had unpadded.
    ``bucketed(s) is s`` when ``s`` already fills a bucket.
    """
    pad = pad_to(len(structure.sequence), multiple)
    if pad == 0:
        return structure

    def grow(array: np.ndarray, *, fill: object) -> np.ndarray:
        """``array`` with ``pad`` further rows of ``fill``."""
        tail = np.full((pad, *array.shape[1:]), fill, dtype=array.dtype)
        return np.concatenate([array, tail])

    chains = structure.chain_index
    return replace(
        structure,
        backbone=grow(structure.backbone, fill=0.0),
        residue_mask=grow(structure.residue_mask, fill=False),
        residue_index=grow(structure.residue_index, fill=0),
        chain_index=grow(chains, fill=int(chains.max()) + 1 if chains.size else 0),
        chain_id=grow(structure.chain_id, fill=""),
        sequence=structure.sequence + "X" * pad,
    )


def read_atoms(path: str | Path) -> AtomTable:
    """Read the first model of a ``.pdb`` / ``.cif`` file (``.gz`` too).

    Returns an :class:`~foldjet.structure.AtomTable` with occupancies, author chain ids
    and numbering: the values ``biotite``'s ``get_structure(model=1)`` gave, read by the
    native parser (no biotite).
    """
    from foldjet.structure import read_structure_file  # noqa: PLC0415

    return read_structure_file(path)


def build_atom_table(
    *,
    coord: np.ndarray,
    chain_id: np.ndarray | str,
    res_id: np.ndarray | int,
    res_name: np.ndarray | str,
    atom_name: np.ndarray | str,
    element: np.ndarray | str | None = None,
    b_factor: np.ndarray | float = 0.0,
    occupancy: np.ndarray | float = 1.0,
    hetero: np.ndarray | bool = False,
    ins_code: np.ndarray | str = "",
) -> AtomTable:
    """One :class:`~foldjet.structure.AtomTable` of ``[N, 3]`` coordinates and per-atom (or broadcast) annotations.

    The one way a design model turns its own arrays into a table for :func:`foldjet.structure.write_pdb`,
    :func:`~foldjet.structure.pdb_bytes` and :func:`~foldjet.structure.write_cif`, instead of formatting records itself.
    ``element`` defaults to the first letter of the atom name (the PDB convention for protein heavy atoms).
    """
    from foldjet.structure import AtomTable as _AtomTable  # noqa: PLC0415

    coord = np.ascontiguousarray(coord, np.float32).reshape(-1, 3)
    n = len(coord)

    def column(value: object, dtype: object) -> np.ndarray:
        array = np.asarray(value)
        if array.ndim == 0:
            array = np.full(n, array)
        if len(array) != n:
            message = f"{len(array)} values for {n} atoms"
            raise ValueError(message)
        return np.ascontiguousarray(array.astype(dtype))

    names = column(atom_name, "U6")
    elements = np.array([str(name)[:1] for name in names], dtype="U2") if element is None else column(element, "U2")
    return _AtomTable(
        coord=coord,
        chain_id=column(chain_id, "U4"),
        res_id=column(res_id, np.int32),
        ins_code=column(ins_code, "U1"),
        res_name=column(res_name, "U5"),
        atom_name=names,
        element=column(elements, "U2"),
        hetero=column(hetero, bool),
        occupancy=column(occupancy, np.float64),
        b_factor=column(b_factor, np.float64),
    )


def _is_protein(atoms: AtomTable) -> np.ndarray:
    """Mark the atoms whose residue is an amino acid.

    That is one of the twenty, or has N, CA and C (ProDy's ``protein`` also takes
    modified amino acids such as MSE). One pass per atom name rather than a Python
    loop over the residues: a 3576-residue file is 28 000 atoms.
    """
    if len(atoms) == 0:
        return np.zeros(0, bool)
    starts = atoms.residue_starts(add_exclusive_stop=True)
    begin, width = starts[:-1], np.diff(starts)
    names = atoms.atom_name

    def anywhere(name: str) -> np.ndarray:
        """Whether each residue holds an atom of that name."""
        return np.add.reduceat((names == name).astype(np.int32), begin) > 0

    standard = np.isin(atoms.res_name[begin], _STANDARD_RESIDUES)
    backbone = anywhere("N") & anywhere("CA") & anywhere("C")
    return np.repeat(standard | backbone, width)


def _residue_codes(atoms: AtomTable) -> np.ndarray:
    """One integer per atom, equal where ``(chain, number, insertion code)`` is.

    The key the original's parser puts its residues in a dictionary under; here it is
    an index instead, so the backbone is filled by one scatter rather than per atom.
    """
    key = np.empty(
        len(atoms),
        dtype=[
            ("chain", atoms.chain_id.dtype),
            ("number", atoms.res_id.dtype),
            ("insertion", atoms.ins_code.dtype),
        ],
    )
    key["chain"] = atoms.chain_id
    key["number"] = atoms.res_id
    key["insertion"] = atoms.ins_code
    return np.unique(key, return_inverse=True)[1].reshape(len(atoms))


def _backbone_atoms(
    atoms: AtomTable, protein: np.ndarray, row: np.ndarray, codes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``([L, 4, 3] N/CA/C/O coordinates, [L, 4] whether each was found)``.

    ``row`` maps a residue code to its position, -1 where there is none. A file that
    repeats a backbone atom inside one residue is filled in file order, the last
    occurrence winning, as the original's loop does; everything else is one scatter.
    """
    length = int(row.max(initial=-1)) + 1
    slot = np.full(len(atoms), -1, np.int64)
    for index, name in enumerate(("N", "CA", "C", "O")):
        slot[atoms.atom_name == name] = index
    at = row[codes]
    chosen = protein & (slot >= 0) & (at >= 0)
    at, which = at[chosen], slot[chosen]

    backbone = np.zeros((length, 4, 3), np.float32)
    present = np.zeros((length, 4), bool)
    coordinates = atoms.coord[chosen]
    flat = at * 4 + which
    if len(np.unique(flat)) == len(flat):
        backbone[at, which] = coordinates
        present[at, which] = True
    else:  # a repeated backbone atom: file order decides, as the original's loop does
        for n, k, coordinate in zip(at, which, coordinates, strict=True):
            backbone[n, k] = coordinate
            present[n, k] = True
    return backbone, present


def read_structure(path: str | Path, chains: tuple[str, ...] = ()) -> Structure:
    """Read the residues and ligand atoms of ``path``, restricted to ``chains``."""
    atoms = read_atoms(path)
    atoms = atoms[atoms.occupancy > 0]
    if chains:
        atoms = atoms[np.isin(atoms.chain_id, chains)]
    protein = _is_protein(atoms)
    water = np.isin(atoms.res_name, _WATER)

    ca = np.flatnonzero(protein & (atoms.atom_name == "CA"))
    if len(ca) == 0:
        message = f"{path}: no protein residue with a CA atom" + (
            f" in chains {chains}" if chains else ""
        )
        raise ValueError(message)

    length = len(ca)
    codes = _residue_codes(atoms)
    row = np.full(int(codes.max()) + 1, -1, np.int64)
    row[codes[ca]] = np.arange(length)  # a repeated key keeps its last CA, as a dict
    backbone, present = _backbone_atoms(atoms, protein, row, codes)

    # a repeated residue number (an insertion code) shifts every later number by one
    numbers = atoms.res_id[ca].astype(np.int64)
    repeated = np.zeros(length, bool)
    repeated[1:] = numbers[1:] == numbers[:-1]
    residue_index = numbers + np.cumsum(repeated)

    chain_id = atoms.chain_id[ca].astype(str)
    _, first, inverse = np.unique(chain_id, return_index=True, return_inverse=True)
    chain_index = np.argsort(np.argsort(first))[inverse.reshape(length)]

    other = ~protein & ~water
    elements, which = np.unique(atoms.element[other], return_inverse=True)
    types = np.array(
        [ATOMIC_NUMBER.get(str(e).upper(), 0) for e in elements], np.int64
    )[which.reshape(len(which))]
    keep = types > 1  # no hydrogen, no unknown element
    return Structure(
        backbone=backbone,
        residue_mask=present.all(1),
        residue_index=residue_index,
        chain_index=chain_index.astype(np.int64),
        chain_id=chain_id,
        sequence="".join(_THREE_TO_ONE.get(name, "X") for name in atoms.res_name[ca]),
        ligand_coordinates=np.asarray(atoms.coord[other][keep], np.float32),
        ligand_types=types[keep],
    )


def ligand_neighbours(structure: Structure, count: int) -> np.ndarray:
    """Per residue, the indices of its nearest ligand atoms (from its virtual CB), nearest first.

    ``[L, min(count, atoms)]`` int16; a masked residue gets ``0 .. taken - 1``. Small enough
    to cross a pipe, so a reader helper can do this part (:func:`nearest_ligand_atoms`
    takes the result back).
    """
    taken = min(count, len(structure.ligand_types))
    if taken == 0:
        return np.zeros((len(structure.sequence), 0), np.int16)
    n, ca, c = (structure.backbone[:, i] for i in range(3))
    b, d = ca - n, c - ca
    cb = -0.58273431 * np.cross(b, d) + 0.56802827 * b - 0.54067466 * d + ca
    distance = ((cb[:, None, :] - structure.ligand_coordinates[None]) ** 2).sum(-1)  # [L, A]
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :taken]
    nearest = np.where(structure.residue_mask[:, None].astype(bool), nearest, np.arange(taken)[None])
    return nearest.astype(np.int16)


def nearest_ligand_atoms(
    structure: Structure, count: int, neighbours: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pick each residue's nearest ligand atoms from its virtual CB, nearest first.

    Returns ``(coordinates [L, count, 3], types [L, count], mask [L, count])``; empty
    slots, and every slot of a masked residue, have mask 0. ``neighbours`` is
    :func:`ligand_neighbours` when it was computed elsewhere.
    """
    length = len(structure.sequence)
    coordinates = np.zeros((length, count, 3), np.float32)
    types = np.zeros((length, count), np.int64)
    mask = np.zeros((length, count), np.float32)
    if len(structure.ligand_types) == 0:
        return coordinates, types, mask
    nearest = (ligand_neighbours(structure, count) if neighbours is None else neighbours).astype(np.intp)
    taken = nearest.shape[1]
    mask[:, :taken] = structure.residue_mask[:, None].astype(np.float32)
    coordinates[:, :taken] = structure.ligand_coordinates[nearest]
    types[:, :taken] = structure.ligand_types[nearest]
    return coordinates, types, mask
