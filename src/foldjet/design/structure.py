"""Read a PDB / mmCIF file as ProteinMPNN / LigandMPNN inputs.

The rules are those of the original LigandMPNN ``parse_PDB`` and ``featurize``: atoms
with zero occupancy are dropped; a residue is a protein residue with a CA atom, and is
masked unless N, CA, C and O all exist; anything that is not one of the twenty amino
acids is ``X``; a repeated residue number (insertion code) shifts every later number by
one; the ligand atoms are everything that is neither protein nor water, without
hydrogens and unknown elements.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
    "chain_order",
    "host_backbone",
    "is_trace",
    "nearest_ligand_atoms",
    "read_atoms",
    "read_structure",
    "renumbered",
    "structure_from_atoms",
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

    # [length, 4, 3]: N, CA, C, O (``None`` when only ``device_backbone`` holds it: see
    # :func:`host_backbone`)
    backbone: np.ndarray | None
    residue_mask: np.ndarray  # [length] bool
    residue_index: np.ndarray  # [length] int
    chain_index: np.ndarray  # [length] int
    chain_id: np.ndarray  # [length] str
    sequence: str
    ligand_coordinates: np.ndarray  # [atoms, 3]
    ligand_types: np.ndarray  # [atoms] atomic numbers
    # [length, 4, 3] float32 on the card, as written (``fused.as_written_device``)
    device_backbone: Any = field(default=None, compare=False, repr=False)
    # every heavy atom of the protein residues ``[atoms, 3]`` float32 and the row (index into the residues) each belongs to: what an
    # interface test by atom distance needs (BindCraft / BindCraft2 / BoltzDesign1 fix the residues with any atom within 4 A of the target).
    # ``None`` where the producer holds the backbone only.
    atom_coordinates: Any = field(default=None, compare=False, repr=False)
    atom_residue: Any = field(default=None, compare=False, repr=False)


def is_trace(structure: Structure) -> bool:
    """Whether the structure is a Calpha trace: no residue holds an N, C or O (a Calpha-only model's input, e.g. Genie 3's designs)."""
    backbone = structure.backbone  # a card-resident structure (the generators' own hand-off) is never a trace
    return backbone is not None and bool(len(backbone)) and not np.asarray(backbone)[:, [0, 2, 3]].any()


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
        backbone=None
        if structure.backbone is None
        else grow(structure.backbone, fill=0.0),
        device_backbone=None
        if structure.device_backbone is None
        else _pad_device(structure.device_backbone, pad),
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


def renumbered(numbers: np.ndarray) -> np.ndarray:
    """Shift every later number by one at a repeated residue number (insertion code)."""
    numbers = np.asarray(numbers).astype(np.int64)
    repeated = np.zeros(len(numbers), bool)
    repeated[1:] = numbers[1:] == numbers[:-1]
    return numbers + np.cumsum(repeated)


def chain_order(chain_id: np.ndarray) -> np.ndarray:
    """Return each residue's chain as the rank of its first appearance (file order)."""
    _, first, inverse = np.unique(chain_id, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse.reshape(len(chain_id))].astype(
        np.int64
    )


def read_structure(path: str | Path, chains: tuple[str, ...] = ()) -> Structure:
    """Read the residues and ligand atoms of ``path``, restricted to ``chains``."""
    return structure_from_atoms(read_atoms(path), chains, source=str(path))


def structure_from_atoms(
    atoms: AtomTable, chains: tuple[str, ...] = (), *, source: str = "atoms"
) -> Structure:
    """Return the residues and ligand atoms of an atom table.

    This is what :func:`read_structure` does once the file is read: one function for
    the file route and for a generator that holds its atoms
    (:mod:`foldjet.design.fused`), so the two cannot differ.
    """
    atoms = atoms[atoms.occupancy > 0]
    if chains:
        atoms = atoms[np.isin(atoms.chain_id, chains)]
    protein = _is_protein(atoms)
    water = np.isin(atoms.res_name, _WATER)

    ca = np.flatnonzero(protein & (atoms.atom_name == "CA"))
    if len(ca) == 0:
        message = f"{source}: no protein residue with a CA atom" + (
            f" in chains {chains}" if chains else ""
        )
        raise ValueError(message)

    length = len(ca)
    codes = _residue_codes(atoms)
    row = np.full(int(codes.max()) + 1, -1, np.int64)
    row[codes[ca]] = np.arange(length)  # a repeated key keeps its last CA, as a dict
    backbone, present = _backbone_atoms(atoms, protein, row, codes)

    residue_index = renumbered(atoms.res_id[ca])
    chain_id = atoms.chain_id[ca].astype(str)
    chain_index = chain_order(chain_id)

    other = ~protein & ~water
    elements, which = np.unique(atoms.element[other], return_inverse=True)
    types = np.array(
        [ATOMIC_NUMBER.get(str(e).upper(), 0) for e in elements], np.int64
    )[which.reshape(len(which))]
    at = row[codes]
    heavy = protein & (at >= 0) & ~np.isin(atoms.element, ("H", "D"))
    keep = types > 1  # no hydrogen, no unknown element
    return Structure(
        backbone=backbone,
        residue_mask=present[:, 1] if not present[:, [0, 2, 3]].any() else present.all(1),  # a file with Calphas only: the Calpha is the residue
        residue_index=residue_index,
        chain_index=chain_index.astype(np.int64),
        chain_id=chain_id,
        sequence="".join(_THREE_TO_ONE.get(name, "X") for name in atoms.res_name[ca]),
        ligand_coordinates=np.asarray(atoms.coord[other][keep], np.float32),
        ligand_types=types[keep],
        atom_coordinates=np.asarray(atoms.coord[heavy], np.float32),
        atom_residue=at[heavy].astype(np.int32),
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
    n, ca, c = (host_backbone(structure)[:, i] for i in range(3))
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


def host_backbone(structure: Structure) -> np.ndarray:
    """Return the ``[L, 4, 3]`` host coordinates (one copy back if on the card)."""
    if structure.backbone is not None:
        return structure.backbone
    return structure.device_backbone.detach().cpu().numpy()


def _pad_device(coordinates: Any, rows: int) -> Any:
    """Pad ``coordinates`` with ``rows`` zero rows (the device twin of ``bucketed``)."""
    import torch  # noqa: PLC0415

    return torch.cat(
        [coordinates, coordinates.new_zeros((rows, *coordinates.shape[1:]))]
    )
