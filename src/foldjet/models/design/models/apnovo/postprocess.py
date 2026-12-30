"""``parse_super_all_atom_prot`` and the PDB writer: the sampled virtual-atom clouds -> a protein."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from foldjet.models.design.models.apnovo.constants import (
    AA_ONE,
    AA_THREE,
    ATOM37_ORDER,
    BACKBONE_ATOM37_MASK,
    RESIDUE_ATOM37_MASK,
)
from foldjet.models.design.shared.residues import atom37_columns

if TYPE_CHECKING:
    from pathlib import Path

CA = ATOM37_ORDER["CA"]


def parse(
    positions: np.ndarray,
    atom_mask: np.ndarray,
    aatype: np.ndarray,
    sequence_mask: np.ndarray,
    fixed_seq_mask: np.ndarray,
    input_aatype: np.ndarray,
    *,
    use_discrete_aatype: bool = True,
    prune_unsupported_atoms: bool = False,
    threshold: float = 1.0,
) -> dict[str, np.ndarray]:
    """One design, ``[L, ...]``: the residue types (discrete track unless it holds a non-amino-acid token, then inferred from which virtual atoms left the CA) and atom37 masks."""
    positions = np.nan_to_num(positions, posinf=1e3, neginf=-1e3)
    dist = np.sqrt(((positions - positions[:, CA : CA + 1]) ** 2).sum(-1))
    dist[:, CA] += 2 * threshold
    inferred = ((dist > threshold) * atom_mask).astype(np.int32)
    overlap = (inferred[:, None, :-1] == RESIDUE_ATOM37_MASK[None, :, :-1]).sum(-1)
    saa_aatype = overlap.argmax(-1)
    valid = (aatype >= 0) & (aatype < 20)
    emitted = np.where(valid, aatype, saa_aatype) if use_discrete_aatype else saa_aatype
    emitted = np.where(
        fixed_seq_mask > 0, input_aatype, emitted
    ) * sequence_mask.astype(np.int64)
    ideal = RESIDUE_ATOM37_MASK[np.clip(emitted, 0, 19)] * sequence_mask[
        :, None
    ].astype(np.int32)
    unsupported = ideal * (1 - inferred) * (1 - BACKBONE_ATOM37_MASK)
    keep = ideal * (1 - unsupported) if prune_unsupported_atoms else ideal
    return {
        "aatype": emitted,
        "atom_mask": keep,
        "positions": positions * keep[..., None],
        "saa_aatype": saa_aatype,
        "unsupported": unsupported.sum(-1),
    }


def sequence(aatype: np.ndarray, sequence_mask: np.ndarray) -> str:
    return "".join(
        AA_ONE[int(a)] for a, m in zip(aatype, sequence_mask, strict=True) if m
    )


def write_complex(
    path: str | Path,
    *,
    positions: np.ndarray,
    atom_mask: np.ndarray,
    aatype: np.ndarray,
    residue_index: np.ndarray,
    chain_index: np.ndarray,
    is_ligand: np.ndarray,
    ligand_atom: list[str | None],
    ligand_name: dict[int, str],
) -> None:
    """The whole design: protein chains (``chain_index`` 1 -> A, 2 -> B, ...) as ``ATOM`` rows, fixed ligands as ``HETATM`` rows (one row per heavy atom, residue name from ``ligand_name`` per chain).

    Written by FoldJet's own writer (:func:`foldjet.data.structure.write_pdb`, through :func:`foldjet.data.structure.build_atom_table`),
    the one the whole repository uses; see ``docs/guides/DESIGN.md`` for how its records differ from the ones this model wrote before.
    """
    from foldjet.data.structure import (
        build_atom_table,
        write_pdb,
    )
    from foldjet.models.design.models.apnovo.ligand import (
        INCLUDED_ELEMENTS,
        NUM_PROTEIN_TYPES,
    )

    count = len(aatype)
    protein = ~np.asarray(is_ligand, bool)
    letters = np.array([chr(ord("A") + (int(c) - 1) % 26) for c in chain_index])
    names = np.array(
        [AA_THREE[int(a)] if p else "" for a, p in zip(aatype, protein, strict=True)]
    )
    atoms = atom37_columns(
        positions,
        np.asarray(atom_mask).astype(bool) & protein[:, None],
        names,
        letters,
        residue_index,
    )
    coord, chain, res_id, res_name, atom_name = (
        atoms[k] for k in ("coord", "chain_id", "res_id", "res_name", "atom_name")
    )
    element, hetero, order = (
        np.array([a[0] for a in atom_name]),
        np.zeros(len(coord), bool),
        atoms["residue"],
    )
    # fixed ligands: one row per heavy atom (the first atom37 slot), placed among the protein rows by residue
    lig = [i for i in range(count) if not protein[i] and atom_mask[i, 0]]
    if lig:
        kind = [
            INCLUDED_ELEMENTS[int(aatype[i]) - NUM_PROTEIN_TYPES]
            if aatype[i] >= NUM_PROTEIN_TYPES
            else "X"
            for i in lig
        ]
        coord = np.concatenate(
            [coord, np.array([positions[i, 0] for i in lig], np.float32).reshape(-1, 3)]
        )
        chain = np.concatenate([chain, letters[lig]])
        res_id = np.concatenate(
            [res_id, np.array([max(int(residue_index[i]), 1) for i in lig], np.int32)]
        )
        res_name = np.concatenate(
            [
                res_name,
                np.array([ligand_name.get(int(chain_index[i]), "LIG") for i in lig]),
            ]
        )
        atom_name = np.concatenate(
            [
                atom_name,
                np.array([ligand_atom[i] or e for i, e in zip(lig, kind, strict=True)]),
            ]
        )
        element = np.concatenate([element, np.array([e.upper() for e in kind])])
        hetero = np.concatenate([hetero, np.ones(len(lig), bool)])
        order = np.concatenate([order, np.array(lig)])
    sort = np.argsort(
        order, kind="stable"
    )  # residue order; within a residue the protein atoms keep their slot order
    table = build_atom_table(
        coord=coord[sort],
        chain_id=chain[sort],
        res_id=res_id[sort],
        res_name=res_name[sort],
        atom_name=atom_name[sort],
        element=element[sort],
        hetero=hetero[sort],
    )
    write_pdb(path, table)
