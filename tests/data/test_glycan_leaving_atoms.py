"""The glycan leaving-atom rules: AF3 drops O1, chai-lab keeps it as a masked token."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from foldjet.data.featurise import assembly
from foldjet.data.featurise.layout import AtomLayout, unwrap
from foldjet.data.featurise.structure import BRANCHED_CHAIN, PROTEIN_CHAIN
from foldjet.runtime import paths

CCD_DATABASE = Path(os.environ.get("FOLDFORGE_TEST_CCD_DB", str(paths.ccd_db())))
UBIQUITIN = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)

#: Ubiquitin N25 glycosylated with NAG(4-1 NAG(4-1 BMA)).
GLYCAN = {
    "name": "glycan",
    "dialect": "alphafold3",
    "version": 2,
    "modelSeeds": [0],
    "sequences": [
        {
            "protein": {
                "id": "A",
                "sequence": UBIQUITIN,
                "unpairedMsa": "",
                "pairedMsa": "",
                "templates": [],
            }
        },
        {"ligand": {"id": "B", "ccdCodes": ["NAG", "NAG", "BMA"]}},
    ],
    "bondedAtomPairs": [
        [["A", 25, "ND2"], ["B", 1, "C1"]],
        [["B", 1, "O4"], ["B", 2, "C1"]],
        [["B", 2, "O4"], ["B", 3, "C1"]],
    ],
}


class _Components(dict):
    """The two components of the unit test, with a glycan set."""

    glycans = frozenset({"NAG"})


def _nag() -> dict[str, list[str]]:
    names = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "N2"]
    names += ["O1", "O3", "O4", "O5", "O6", "O7"]
    bonds = [
        ("C1", "C2"),
        ("C1", "O1"),
        ("C1", "O5"),
        ("C2", "C3"),
        ("C2", "N2"),
        ("C3", "C4"),
        ("C3", "O3"),
        ("C4", "C5"),
        ("C4", "O4"),
        ("C5", "C6"),
        ("C5", "O5"),
        ("C6", "O6"),
        ("C7", "C8"),
        ("C7", "N2"),
        ("C7", "O7"),
    ]
    return {
        "_chem_comp_atom.atom_id": names,
        "_chem_comp_atom.type_symbol": [n[0] for n in names],
        "_chem_comp_bond.atom_id_1": [a for a, _ in bonds],
        "_chem_comp_bond.atom_id_2": [b for _, b in bonds],
    }


def _bonds(rows: list[tuple[tuple, tuple]]) -> AtomLayout:
    def column(index: int, dtype: type) -> np.ndarray:
        return np.array([[a[index], b[index]] for a, b in rows], dtype=dtype)

    return AtomLayout(
        chain_id=column(0, object),
        res_id=column(1, int),
        res_name=column(2, object),
        atom_name=column(3, object),
        chain_type=column(4, object),
    )


def _flat(residues: list[tuple[str, int]]) -> AtomLayout:
    names = _nag()["_chem_comp_atom.atom_id"]
    rows = [(c, r, n) for c, r in residues for n in names]
    return AtomLayout(
        chain_id=np.array([c for c, _, _ in rows], dtype=object),
        res_id=np.array([r for _, r, _ in rows], dtype=int),
        atom_name=np.array([n for _, _, n in rows], dtype=object),
    )


def test_bonded_c1_loses_o1_never_the_ring_oxygen():
    ccd = _Components(NAG=_nag())
    branched = BRANCHED_CHAIN
    # protein ND2 - NAG 1 C1, and NAG 1 O4 - NAG 2 C1
    polymer = _bonds(
        [(("A", 25, "ASN", "ND2", PROTEIN_CHAIN), ("B", 1, "NAG", "C1", branched))]
    )
    sugars = _bonds(
        [(("B", 1, "NAG", "O4", branched), ("B", 2, "NAG", "C1", branched))]
    )
    flat = _flat([("B", 1), ("B", 2)])
    masked = assembly.masked_leaving_atoms(flat, ccd, polymer, sugars)
    assert masked == {("B", 1, "O1"), ("B", 2, "O1")}
    # an unbonded glycan loses nothing
    assert assembly.masked_leaving_atoms(flat, ccd, None, None) == frozenset()


@pytest.mark.skipif(not CCD_DATABASE.exists(), reason="CCD database not installed")
def test_chai_rule_keeps_three_masked_o1_tokens():
    from foldjet.data.ccd import CCDDatabase
    from foldjet.data.featurise import pipeline
    from foldjet.data.featurise.ccd import ChemComps
    from foldjet.data.featurise.query import FoldInput

    query = FoldInput.from_json(json.dumps(GLYCAN), json_path=None)
    ccd = ChemComps.from_database(CCDDatabase(CCD_DATABASE), query.user_ccd)
    drop, mask = (
        pipeline.featurise(query, ccd, glycan_leaving=rule)[0].example
        for rule in ("drop", "mask")
    )
    assert int(drop["seq_mask"].sum()) == 115
    assert int(mask["seq_mask"].sum()) == 118
    layout = unwrap(mask["token_atoms_layout"])
    atoms = np.asarray(mask["pred_dense_atom_mask"]).astype(bool)
    atomless = [t for t in range(118) if not atoms[t].any()]
    assert atomless == [85, 100, 112]
    assert [str(layout.atom_name[t, 0]) for t in atomless] == ["O1"] * 3
    # the masked atoms keep their reference features
    assert all(np.asarray(mask["ref_mask"])[t, 0] for t in atomless)
    # both rules write the same atoms
    for key in ("flat_output_layout", "empty_output_struc"):
        a, b = unwrap(drop[key]), unwrap(mask[key])
        names = (a.atom_name, b.atom_name)
        assert list(names[0]) == list(names[1])
    assert not np.isin(["O1"], unwrap(mask["flat_output_layout"]).atom_name).any()
