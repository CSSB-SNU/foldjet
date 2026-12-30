"""Reading backbones and writing designs, with FoldJet's native structure reader and writers (no biotite, no gemmi).

A complex is one token stream in ESM3: the chains' residues one after the other with a ``|`` (chain break) between
two chains, whose coordinates are NaN. Reading takes the residues the release's ``ProteinChain.from_pdb`` takes
(amino-acid residues that are not HETATM, every one kept, an unresolved N / CA / C as NaN), and writing splits the
stream again at the breaks.
"""

from __future__ import annotations

import itertools
import string
from pathlib import Path

import numpy as np

from foldjet.models.design.shared.residues import ONE_TO_THREE, THREE_TO_ONE

_CHAIN_NAMES = string.ascii_uppercase + string.ascii_lowercase + string.digits
BREAK = "|"


def _chain_residues(atoms, chain_id: str) -> tuple[np.ndarray, str]:
    """``([L, 3, 3] N / CA / C (NaN where an atom is missing), sequence)`` of one chain of a table of atoms."""
    from foldjet.data.structure.aw_metrics import filter_amino_acids

    chain = atoms[
        filter_amino_acids(atoms)
        & ~atoms.hetero.astype(bool)
        & (atoms.chain_id == chain_id)
    ]
    starts = chain.residue_starts(add_exclusive_stop=True)
    coords = np.full((len(starts) - 1, 3, 3), np.nan, np.float32)
    letters = []
    slot = {"N": 0, "CA": 1, "C": 2}
    for residue, (lo, hi) in enumerate(itertools.pairwise(starts)):
        letters.append(THREE_TO_ONE.get(str(chain.res_name[lo]), "X"))
        for atom in range(
            lo, hi
        ):  # a repeated atom name: the last one wins, as the release's loop
            where = slot.get(str(chain.atom_name[atom]))
            if where is not None:
                coords[residue, where] = chain.coord[atom]
    return coords, "".join(letters)


def read_complex(
    path: str | Path, chains: str | None = None
) -> tuple[np.ndarray, str, list[str]]:
    """``([L, 3, 3] backbone, sequence with | between chains, chain ids)`` of the chains named by ``chains``.

    ``chains``: ``None`` = the first chain of the file (what the release's ``from_pdb`` detects), ``"A"``,
    ``"A,B"`` (in that order) or ``"all"`` (every chain with amino-acid residues). Break rows of the backbone are NaN.
    """
    from foldjet.data.structure.aw_metrics import filter_amino_acids
    from foldjet.models.design.shared.structure import read_atoms

    atoms = read_atoms(path)
    atoms = atoms[atoms.occupancy > 0]
    present = [
        str(c)
        for c in dict.fromkeys(atoms.chain_id.tolist())
        if (
            filter_amino_acids(atoms)
            & ~atoms.hetero.astype(bool)
            & (atoms.chain_id == c)
        ).any()
    ]
    if not present:
        message = f"{path}: no amino-acid residue"
        raise ValueError(message)
    if chains is None:
        wanted = (
            [str(atoms.chain_id[0])]
            if str(atoms.chain_id[0]) in present
            else present[:1]
        )
    elif chains == "all":
        wanted = present
    else:
        wanted = [c.strip() for c in chains.split(",") if c.strip()]
        absent = [c for c in wanted if c not in present]
        if absent:
            message = f"{path}: no amino-acid residue in chain(s) {absent}; chains with residues: {present}"
            raise ValueError(message)
    pieces, letters = [], []
    for index, chain_id in enumerate(wanted):
        coords, sequence = _chain_residues(atoms, chain_id)
        if index:
            pieces.append(np.full((1, 3, 3), np.nan, np.float32))
            letters.append(BREAK)
        pieces.append(coords)
        letters.append(sequence)
    return np.concatenate(pieces), "".join(letters), wanted


def read_backbone(path: str | Path, chain: str | None = None) -> tuple[np.ndarray, str]:
    """``([L, 3, 3] N / CA / C coordinates (NaN where an atom is missing), sequence)``; see :func:`read_complex` for ``chain``."""
    coords, sequence, _ = read_complex(path, chain)
    return coords, sequence


def segments(sequence: str) -> list[tuple[int, int]]:
    """``(start, stop)`` rows of each chain of a stream with ``|`` breaks."""
    out, start = [], 0
    for index, letter in enumerate(sequence + BREAK):
        if letter == BREAK:
            out.append((start, index))
            start = index + 1
    return out


def _atoms_of(
    backbone: np.ndarray,
    sequence: str,
    plddt: np.ndarray | None,
    chain_ids: list[str] | None,
):
    """``(rows of (chain, residue number, residue name, atom name, element, xyz, b-factor))``."""
    names = chain_ids or [
        _CHAIN_NAMES[i % len(_CHAIN_NAMES)] for i in range(len(segments(sequence)))
    ]
    rows = []
    for chain, (start, stop) in enumerate(segments(sequence)):
        for number, index in enumerate(range(start, stop), start=1):
            if index >= backbone.shape[0]:
                break
            residue = ONE_TO_THREE.get(sequence[index], "UNK")
            bfactor = (
                100.0 * float(plddt[index])
                if plddt is not None and np.isfinite(plddt[index])
                else 0.0
            )
            for atom, element, xyz in zip(
                ("N", "CA", "C", "O"), "NCCO", backbone[index], strict=True
            ):
                if np.isfinite(xyz).all():
                    rows.append(
                        (names[chain], number, residue, atom, element, xyz, bfactor)
                    )
    return rows


def atom_table(
    backbone: np.ndarray,
    sequence: str,
    plddt: np.ndarray | None,
    *,
    chain_ids: list[str] | None = None,
):
    """The design's atoms as an :class:`~foldjet.data.structure.AtomTable` (B-factor = pLDDT x 100), for FoldJet's own writers."""
    from foldjet.data.structure import build_atom_table

    rows = _atoms_of(backbone, sequence, plddt, chain_ids)
    return build_atom_table(
        coord=np.array([r[5] for r in rows], np.float32).reshape(-1, 3),
        chain_id=np.array([r[0][:1] for r in rows]),
        res_id=np.array([r[1] for r in rows], np.int32),
        res_name=np.array([r[2] for r in rows]),
        atom_name=np.array([r[3] for r in rows]),
        element=np.array([r[4] for r in rows]),
        b_factor=np.array([r[6] for r in rows], np.float64),
    )


def pdb_text(
    backbone: np.ndarray,
    sequence: str,
    plddt: np.ndarray | None,
    *,
    chain_ids: list[str] | None = None,
) -> str:
    """PDB records of ``[L, 4, 3]`` N / CA / C / O with pLDDT (0..1 scaled to 0..100) as the B-factor; ``|`` splits chains.

    Written by :func:`foldjet.data.structure.pdb_bytes`, the repository's own writer (no model-private record formatting);
    see ``docs/guides/DESIGN.md`` for how its records differ from the ones this model wrote before (no ``TER``).
    """
    from foldjet.data.structure import pdb_bytes

    return pdb_bytes(
        atom_table(backbone, sequence, plddt, chain_ids=chain_ids)
    ).decode()


def cif_text(
    backbone: np.ndarray,
    sequence: str,
    plddt: np.ndarray | None,
    *,
    name: str = "esm3",
    chain_ids: list[str] | None = None,
) -> str:
    """The same atoms as mmCIF text, written by :func:`foldjet.data.structure.cif_bytes` (B-factor = pLDDT x 100)."""
    from foldjet.data.structure import cif_bytes

    return cif_bytes(
        atom_table(backbone, sequence, plddt, chain_ids=chain_ids), block=name
    ).decode()
