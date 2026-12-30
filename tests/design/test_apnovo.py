"""AlphaProtein Novo, natively: the terms gate, the checkpoint container, the motif string and the output parser (CPU only; the parity with upstream's JAX network is
``tools/design_measure/apnovo_parity.py`` / ``apnovo_sampler_parity.py``)."""

from __future__ import annotations

import io
import sys

import numpy as np
import pytest

from foldjet.models.design.models.apnovo import TermsNotAccepted, features, ligand
from foldjet.models.design.models.apnovo.checkpoint import (
    read_checkpoint,
    write_checkpoint,
)
from foldjet.models.design.models.apnovo.constants import RESIDUE_ATOM37_MASK
from foldjet.models.design.models.apnovo.postprocess import parse
from foldjet.models.design.models.apnovo.sampler import (
    SamplingConfig,
    lognormal_timesteps,
    sequence_alpha,
)
from foldjet.models.design.shared import terms as design_terms


def test_refuses_without_flag_and_prints_terms() -> None:
    stream = io.StringIO()
    with pytest.raises(TermsNotAccepted, match="--accept-terms"):
        design_terms.require("apnovo", accepted=False, stream=stream)
    assert "non-commercial" in stream.getvalue()
    design_terms.require(
        "apnovo", accepted=True, stream=io.StringIO()
    )  # with the flag the run goes ahead


def test_environment_never_accepts(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "FOLDJET_APN_TERMS_ACCEPTED",
        "APN_ACCEPT_TERMS",
        "ACCEPT_APN_TERMS",
        "FOLDJET_ACCEPT_TERMS",
    ):
        monkeypatch.setenv(name, "1")
    with pytest.raises(TermsNotAccepted):
        design_terms.require("apnovo", accepted=False, stream=io.StringIO())


def test_checkpoint_roundtrip(tmp_path) -> None:
    pytest.importorskip("zstandard")
    flat = {
        "A_0/Linear_0/weights": np.arange(12, dtype=np.float32).reshape(3, 4),
        "A_0/Linear_0/bias": np.ones(4, np.float32),
    }
    write_checkpoint(flat, tmp_path / "generator.bin.zst")
    back = read_checkpoint(tmp_path)
    assert set(back) == set(flat)
    assert all(np.array_equal(back[k], flat[k]) for k in flat)


def test_nothing_of_jax_is_imported() -> None:
    assert not {"jax", "flax", "haiku", "alphafold3", "alphaprotein_novo"} & set(
        sys.modules
    )


def test_motif_strings() -> None:
    f = features
    assert (
        f.ints("-3-2") == (-3, -2, -1, 0, 1, 2)
        and f.ints("7") == (7,)
        and f.ints("5-7") == (5, 6, 7)
    )
    assert f.processed_motif("A1,A2|10,{},3,{},5") == "10,A1,3,A2,5"
    assert f.extract_motifs("10,A1,3,A2,5/B1") == "A1,A2"
    rng = np.random.default_rng(0)
    m = f.sample_designable_lengths("10-20,A1,5-10,A2,3", rng, "30-40")
    parts = m.split(",")
    assert (
        30 <= sum(int(s) if s.isdigit() else 1 for s in parts) <= 40
        and "A1" in parts
        and "A2" in parts
    )
    assert f.sample_designable_lengths("10,A1,5", rng, None) == "10,A1,5"
    with pytest.raises(ValueError, match="range"):
        f.sample_designable_lengths("10-20,A1", rng, "100-200")


_CIF = """data_t
loop_
_chem_comp.id
_chem_comp.pdbx_smiles
ALA ?
LIG "CCO"
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
{rows}
"""


def _cif(tmp_path):
    rows, i = [], 1
    for r in range(1, 5):
        for k, (a, e) in enumerate((("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"))):
            rows.append(
                f"ATOM {i} {e} {a} . ALA A {r} {r + 10} A {r * 3.8 + k:.3f} {k * 0.5:.3f} 0.000 1.00 10.00 1"
            )
            i += 1
    for a, e, x in (("C1", "C", 0.0), ("C2", "C", 1.5), ("O1", "O", 2.4)):
        rows.append(
            f"HETATM {i} {e} {a} . LIG B . 1 B {x:.3f} 5.000 5.000 1.00 10.00 1"
        )
        i += 1
    path = tmp_path / "t.cif"
    path.write_text(_CIF.format(rows="\n".join(rows)))
    return path


class _ThreeAtomLig(ligand.ComponentSource):
    """`LIG` as this fixture writes it: the three atoms of its one HETATM residue.

    The code `LIG` is a real CCD entry of eighteen heavy atoms, and a component is
    resolved against the wwPDB file or the CCD database before an input file's own
    table (`ComponentSource.record`), so without this the featuriser builds the
    entry's eighteen tokens and masks fifteen of them -- correctly, and about the
    CCD rather than about the featuriser.
    """

    def record(self, code: str) -> dict[str, list[str]]:
        assert code == "LIG"
        return {
            "_chem_comp_atom.atom_id": ["C1", "C2", "O1"],
            "_chem_comp_atom.type_symbol": ["C", "C", "O"],
        }


def test_featuriser_on_a_small_structure(tmp_path) -> None:
    struct = features.read_structure(_cif(tmp_path), _ThreeAtomLig())
    assert struct.auth_to_internal[("A", 12)] == ("A", 2)
    job = features.Job("t", tmp_path / "t.cif", "3,A12-13,2/B1", "", 1, None, 0, 10)
    p = features.prepare(
        job, 0, struct, 0, sampled="3,A2-3,2/B1", rotation=np.eye(3)
    )  # author numbering: A2-3 = ids 2-3, B1 = the ligand
    raw = p.raw
    assert p.length == 7 + 3 and raw.is_ligand.sum() == 3
    assert raw.chain_index.tolist() == [1] * 7 + [
        2
    ] * 3 and raw.residue_index.tolist() == [1, 2, 3, 4, 5, 6, 7, 0, 1, 2]
    assert raw.fixed_seq_mask.tolist() == [0, 0, 0, 1, 1, 0, 0, 1, 1, 1]
    assert raw.ligand_atom[7:] == ["C1", "C2", "O1"] and raw.ligand_hybridization[
        7:
    ].tolist() == [4, 4, 4]
    assert (
        len(raw.u_aatype) == 2 + 3
    )  # the two motif residues and the ligand atoms, always passed as unindexed rows too
    assert p.positions.shape == (10, 37, 3)


def test_internal_numbering_matches_author_numbering(tmp_path) -> None:
    struct = features.read_structure(_cif(tmp_path), _ThreeAtomLig())
    kw = {"sampled": "3,A2-3,2/B1", "rotation": np.eye(3)}
    a = features.prepare(
        features.Job("t", tmp_path / "t.cif", "3,A12-13,2/B1", "", 1, None, 0, 10),
        0,
        struct,
        0,
        **kw,
    )
    b = features.prepare(
        features.Job(
            "t",
            tmp_path / "t.cif",
            "3,A2-3,2/B1",
            "",
            1,
            None,
            0,
            10,
            is_author_naming=False,
        ),
        0,
        struct,
        0,
        **kw,
    )
    assert np.array_equal(a.raw.fixed_atom_mask, b.raw.fixed_atom_mask) and np.allclose(
        a.positions, b.positions
    )


def test_reseq_and_unindexed_rows(tmp_path) -> None:
    struct = features.read_structure(_cif(tmp_path))
    job = features.Job(
        "t",
        tmp_path / "t.cif",
        "3,A2-3,2",
        "",
        1,
        None,
        0,
        10,
        reseq_residues="A3",
        is_author_naming=False,
    )
    raw = features.prepare(
        job, 0, struct, 0, sampled="3,A2-3,2", rotation=np.eye(3)
    ).raw
    assert (
        raw.fixed_seq_mask.tolist() == [0, 0, 0, 1, 0, 0, 0]
        and raw.crop_aatype[4] == 0
        and raw.fixed_atom_mask[4].sum() == 4
    )  # indexed: backbone only, sequence free
    assert raw.u_aatype_mask.tolist() == [1, 0] and raw.u_res_id.tolist() == [2, 3]


def test_timesteps_and_alpha() -> None:
    cfg = SamplingConfig()
    t = lognormal_timesteps(cfg)
    assert t.shape == (1000,)
    assert abs(float(t[0]) - 100.0) < 1e-2 and abs(float(t[-1]) - 0.01) < 1e-5
    a = sequence_alpha(t, cfg)
    assert float(a[-1]) == pytest.approx(1.0, abs=1e-6) and float(
        a[0]
    ) == pytest.approx(0.0, abs=1e-3)


def test_write_complex_goes_through_foldjets_own_writer(tmp_path) -> None:
    """Protein rows as ATOM, the fixed ligand as HETATM, read back by the repository's own reader."""
    from foldjet.data.structure import read_structure_file
    from foldjet.models.design.models.apnovo.postprocess import write_complex

    length = 3
    atom_mask = np.zeros((length, 37), np.int32)
    atom_mask[:2, :4] = 1  # two residues, backbone atoms N CA C CB
    atom_mask[2, 0] = 1  # the ligand atom
    positions = (
        np.arange(length * 37 * 3, dtype=np.float32).reshape(length, 37, 3) / 10.0
    )
    path = tmp_path / "design.pdb"
    write_complex(
        path,
        positions=positions,
        atom_mask=atom_mask,
        aatype=np.array([0, 5, 21]),  # ALA, GLU, the first ligand element (C)
        residue_index=np.array([1, 2, 1]),
        chain_index=np.array([1, 1, 2]),
        is_ligand=np.array([False, False, True]),
        ligand_atom=[None, None, "C1"],
        ligand_name={2: "LIG"},
    )
    atoms = read_structure_file(path)
    assert len(atoms) == 2 * 4 + 1
    assert atoms.hetero.tolist() == [False] * 8 + [True]
    assert atoms.chain_id.tolist() == ["A"] * 8 + ["B"]
    assert (
        atoms.res_name.tolist()[:1] == ["ALA"] and atoms.res_name.tolist()[-1] == "LIG"
    )
    assert (
        atoms.atom_name.tolist()[:4] == ["N", "CA", "C", "CB"]
        and atoms.atom_name.tolist()[-1] == "C1"
    )
    assert np.allclose(atoms.coord[0], positions[0, 0], atol=1e-3)
    assert path.read_text().endswith("END\n")


def test_parse_infers_residue_from_atoms_that_left_the_placeholder() -> None:
    length = 2
    atom_mask = np.ones((length, 37), np.int32)
    positions = np.zeros((length, 37, 3), np.float32)
    # residue 0 looks like GLY: only the glycine atoms are away from CA; residue 1 is a fixed motif residue
    gly = RESIDUE_ATOM37_MASK[7]
    positions[0] = np.where(
        gly[:, None] > 0, np.arange(37)[:, None] * 2.0 + 3.0, 5.0
    )  # CA (slot 1) is at 5; atoms off the glycine set sit on it
    out = parse(
        positions,
        atom_mask,
        aatype=np.array([64, 3]),
        sequence_mask=np.ones(2),
        fixed_seq_mask=np.array([0, 1]),
        input_aatype=np.array([0, 5]),
        use_discrete_aatype=True,
    )
    assert out["aatype"][0] == 7 and out["aatype"][1] == 5
