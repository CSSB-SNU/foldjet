"""The one residue / atom37 table (CPU): the tables agree with what the writers had, and the shared atom37 -> rows function reproduces the two writers it replaced."""

from __future__ import annotations

import numpy as np

from foldjet.data.structure import pdb_bytes
from foldjet.models.design.hallucination.designs import atom_table
from foldjet.models.design.shared import residues

_AA = "ARNDCQEGHILKMFPSTWYV"
_THREE = [
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
]


def test_tables() -> None:
    assert residues.AA_ONE == _AA
    assert tuple(_THREE) == residues.AA_THREE
    assert dict(zip(_AA, _THREE, strict=True)) == residues.ONE_TO_THREE
    assert dict(zip(_THREE, _AA, strict=True)) == residues.THREE_TO_ONE
    assert len(residues.ATOM37) == 37
    assert residues.ATOM37[:5] == ("N", "CA", "C", "CB", "O")
    assert residues.ATOM37_BACKBONE == (0, 1, 2, 4)


def _random_complex(seed: int, length: int = 17) -> tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    positions = rng.normal(size=(length, 37, 3)).astype(np.float32) * 10
    mask = (rng.random((length, 37)) > 0.6).astype(np.float32)
    mask[:, :3] = 1
    return positions, mask, "".join(rng.choice(list(_AA + "X"), length))


def test_atom_table_matches_the_old_loop() -> None:
    positions, mask, aatype = _random_complex(0)
    payload = {
        "positions": positions,
        "atom_mask": mask,
        "aatype": aatype,
        "target_len": 9,
    }
    new = pdb_bytes(atom_table(payload))
    from foldjet.data.structure import build_atom_table

    starts = np.cumsum([0, 9, len(aatype) - 9])
    rows = []
    for r, letter in enumerate(aatype):
        which = int(np.searchsorted(starts, r, side="right")) - 1
        for a, name in enumerate(residues.ATOM37):
            if mask[r, a] > 0.5:
                rows.append(
                    (
                        positions[r, a],
                        "AB"[which],
                        r - int(starts[which]) + 1,
                        residues.ONE_TO_THREE.get(letter, "UNK"),
                        name,
                    )
                )
    old = build_atom_table(
        coord=np.asarray([r[0] for r in rows], np.float32).reshape(-1, 3),
        chain_id=np.asarray([r[1] for r in rows]),
        res_id=np.asarray([r[2] for r in rows], np.int32),
        res_name=np.asarray([r[3] for r in rows]),
        atom_name=np.asarray([r[4] for r in rows]),
    )
    assert new == pdb_bytes(old)


def test_apnovo_write_complex_matches_the_old_loop(tmp_path) -> None:
    from foldjet.data.structure import build_atom_table, write_pdb
    from foldjet.models.design.models.apnovo.constants import AA_THREE, ATOM37
    from foldjet.models.design.models.apnovo.ligand import (
        INCLUDED_ELEMENTS,
        NUM_PROTEIN_TYPES,
    )
    from foldjet.models.design.models.apnovo.postprocess import write_complex

    length = 14
    positions, mask, _ = _random_complex(1, length)
    rng = np.random.default_rng(2)
    aatype = rng.integers(0, 20, length)
    is_ligand = np.zeros(length, bool)
    is_ligand[[3, 4, 11]] = True
    aatype[is_ligand] = NUM_PROTEIN_TYPES
    chain_index = np.where(np.arange(length) < 8, 1, 2)
    chain_index[is_ligand] = 3
    residue_index = np.arange(1, length + 1)
    ligand_atom = [None] * length
    ligand_atom[4] = "C1"
    names = {3: "LIG"}
    write_complex(
        tmp_path / "new.pdb",
        positions=positions,
        atom_mask=mask,
        aatype=aatype,
        residue_index=residue_index,
        chain_index=chain_index,
        is_ligand=is_ligand,
        ligand_atom=ligand_atom,
        ligand_name=names,
    )
    rows = []
    for i in range(length):
        chain = chr(ord("A") + (int(chain_index[i]) - 1) % 26)
        if is_ligand[i]:
            if not mask[i, 0]:
                continue
            element = (
                INCLUDED_ELEMENTS[int(aatype[i]) - NUM_PROTEIN_TYPES]
                if aatype[i] >= NUM_PROTEIN_TYPES
                else "X"
            )
            rows.append(
                (
                    positions[i, 0],
                    chain,
                    max(int(residue_index[i]), 1),
                    names.get(int(chain_index[i]), "LIG"),
                    ligand_atom[i] or element,
                    element.upper(),
                    True,
                )
            )
            continue
        for a in np.flatnonzero(mask[i]):
            rows.append(
                (
                    positions[i, a],
                    chain,
                    int(residue_index[i]),
                    AA_THREE[int(aatype[i])],
                    ATOM37[a],
                    ATOM37[a][0],
                    False,
                )
            )
    table = build_atom_table(
        coord=np.array([r[0] for r in rows], np.float32).reshape(-1, 3),
        chain_id=np.array([r[1] for r in rows]),
        res_id=np.array([r[2] for r in rows], np.int32),
        res_name=np.array([r[3] for r in rows]),
        atom_name=np.array([r[4] for r in rows]),
        element=np.array([r[5] for r in rows]),
        hetero=np.array([r[6] for r in rows], bool),
    )
    write_pdb(tmp_path / "old.pdb", table)
    assert (tmp_path / "new.pdb").read_bytes() == (tmp_path / "old.pdb").read_bytes()
