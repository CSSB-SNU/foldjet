# ruff: noqa: E501
"""``parse_super_all_atom_prot`` and the PDB writer: the sampled virtual-atom clouds -> a protein."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from foldjet.design.apnovo.constants import AA_ONE, AA_THREE, ATOM37, ATOM37_ORDER, BACKBONE_ATOM37_MASK, RESIDUE_ATOM37_MASK

CA = ATOM37_ORDER["CA"]


def parse(
    positions: np.ndarray, atom_mask: np.ndarray, aatype: np.ndarray, sequence_mask: np.ndarray, fixed_seq_mask: np.ndarray, input_aatype: np.ndarray,
    *, use_discrete_aatype: bool = True, prune_unsupported_atoms: bool = False, threshold: float = 1.0,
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
    emitted = np.where(fixed_seq_mask > 0, input_aatype, emitted) * sequence_mask.astype(np.int64)
    ideal = RESIDUE_ATOM37_MASK[np.clip(emitted, 0, 19)] * sequence_mask[:, None].astype(np.int32)
    unsupported = ideal * (1 - inferred) * (1 - BACKBONE_ATOM37_MASK)
    keep = ideal * (1 - unsupported) if prune_unsupported_atoms else ideal
    return {"aatype": emitted, "atom_mask": keep, "positions": positions * keep[..., None], "saa_aatype": saa_aatype, "unsupported": unsupported.sum(-1)}


def write_pdb(path: str | Path, positions: np.ndarray, atom_mask: np.ndarray, aatype: np.ndarray, residue_index: np.ndarray, sequence_mask: np.ndarray, chain: str = "A") -> None:
    """Plain PDB ``ATOM`` records of the designed chain (heavy atoms; no hydrogens, no ligands)."""
    lines, serial = [], 1
    for i in np.flatnonzero(sequence_mask):
        name = AA_THREE[int(aatype[i])]
        for a in np.flatnonzero(atom_mask[i]):
            x, y, z = positions[i, a]
            atom = ATOM37[a]
            lines.append(f"ATOM  {serial:5d} {atom:<4s} {name} {chain}{int(residue_index[i]):4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {atom[0]:>2s}")
            serial += 1
    Path(path).write_text("\n".join([*lines, "END", ""]))


def sequence(aatype: np.ndarray, sequence_mask: np.ndarray) -> str:
    return "".join(AA_ONE[int(a)] for a, m in zip(aatype, sequence_mask, strict=True) if m)


def write_complex(
    path: str | Path, *, positions: np.ndarray, atom_mask: np.ndarray, aatype: np.ndarray, residue_index: np.ndarray, chain_index: np.ndarray, is_ligand: np.ndarray,
    ligand_atom: list[str | None], ligand_name: dict[int, str],
) -> None:
    """The whole design: protein chains (``chain_index`` 1 -> A, 2 -> B, ...) as ``ATOM`` rows, fixed ligands as ``HETATM`` rows (one row per heavy atom, residue name from ``ligand_name`` per chain)."""
    from foldjet.design.apnovo.ligand import INCLUDED_ELEMENTS, NUM_PROTEIN_TYPES  # noqa: PLC0415

    lines, serial = [], 1
    for i in range(len(aatype)):
        chain = chr(ord("A") + (int(chain_index[i]) - 1) % 26)
        if is_ligand[i]:
            if not atom_mask[i, 0]:
                continue
            x, y, z = positions[i, 0]
            element = INCLUDED_ELEMENTS[int(aatype[i]) - NUM_PROTEIN_TYPES] if aatype[i] >= NUM_PROTEIN_TYPES else "X"
            name = ligand_atom[i] or element
            lines.append(f"HETATM{serial:5d} {name:<4s} {ligand_name.get(int(chain_index[i]), 'LIG'):>3s} {chain}{max(int(residue_index[i]), 1):4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element.upper():>2s}")
            serial += 1
            continue
        res = AA_THREE[int(aatype[i])]
        for a in np.flatnonzero(atom_mask[i]):
            x, y, z = positions[i, a]
            atom = ATOM37[a]
            lines.append(f"ATOM  {serial:5d} {atom:<4s} {res} {chain}{int(residue_index[i]):4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {atom[0]:>2s}")
            serial += 1
    Path(path).write_text("\n".join([*lines, "END", ""]))
