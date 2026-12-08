"""A polymer-ligand bond lands on the token that holds the bonded atom."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from foldjet.data.featurise.layout import AtomLayout
from foldjet.data.featurise.tokens import PaddingShapes, polymer_ligand_bond_info

PEPTIDE = "polypeptide(L)"
LIGAND = "non-polymer"


def _layout(
    rows: list[tuple[str, int, str, str]], shape: tuple[int, ...]
) -> AtomLayout:
    chain, res, atom, kind = zip(*rows, strict=True)
    return AtomLayout(
        atom_name=np.array(atom, dtype=object).reshape(shape),
        res_id=np.array(res, dtype=int).reshape(shape),
        chain_id=np.array(chain, dtype=object).reshape(shape),
        chain_type=np.array(kind, dtype=object).reshape(shape),
    )


def test_a_bond_to_a_per_atom_residue_uses_that_atoms_token():
    # Tokens: ALA 1 (one token, centre CA); SEP 2 tokenised per atom (N, CA,
    # OG, P); the ligand atom B1 C1.
    token_rows = [
        ("A", 1, "CA", PEPTIDE),
        ("A", 2, "N", PEPTIDE),
        ("A", 2, "CA", PEPTIDE),
        ("A", 2, "OG", PEPTIDE),
        ("A", 2, "P", PEPTIDE),
        ("B", 1, "C1", LIGAND),
    ]
    pad = ("", 0, "", "")
    # token atoms: ALA holds N, CA, CB; every other token holds its own atom.
    atom_rows = [
        ("A", 1, "N", PEPTIDE),
        ("A", 1, "CA", PEPTIDE),
        ("A", 1, "CB", PEPTIDE),
    ]
    for row in token_rows[1:]:
        atom_rows += [row, pad, pad]
    tokens = SimpleNamespace(
        all_tokens=_layout(token_rows, (6,)),
        all_token_atoms_layout=_layout(atom_rows, (6, 3)),
    )
    bonds = _layout(
        [
            ("A", 2, "P", PEPTIDE),
            ("B", 1, "C1", LIGAND),  # modified residue
            ("A", 1, "CB", PEPTIDE),
            ("B", 1, "C1", LIGAND),  # standard residue
        ],
        (2, 2),
    )
    padding = PaddingShapes(
        num_tokens=8, msa_size=1, num_chains=2, num_templates=0, num_atoms=24
    )
    info = polymer_ligand_bond_info(tokens, bonds, padding)  # pyright: ignore[reportArgumentType]
    idx = info["tokens_to_polymer_ligand_bonds:gather_idxs"]
    mask = info["tokens_to_polymer_ligand_bonds:gather_mask"]
    assert mask[:2].all()
    # SEP's P is token 4, not SEP's CA (token 2); ALA's CB lands on ALA's token.
    assert idx[0].tolist() == [4, 5]
    assert idx[1].tolist() == [0, 5]
    assert not mask[2:].any()
