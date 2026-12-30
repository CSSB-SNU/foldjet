"""The native mmCIF / PDB reader and writer: grammar edge cases and round trips."""

from __future__ import annotations

import gzip

import numpy as np
import pytest

from foldjet.data.structure import read_cif, read_pdb, write_cif, write_pdb
from foldjet.data.structure.io import read_cif_block

CIF = """data_one
#
_entry.id one
_cell.length_a 10.0
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 ? 1.000 2.000 3.000 1.00 10.00 5 ALA B N 1
ATOM 2 C "C1'" . ALA A 1 A 4.0(2) 5.000 6.000 0.50 ? 5 ALA B "C1'" 1
HETATM 3 O O A HOH A . . 7.000 8.000 9.000 1.00 20.00 9 HOH B O 1
HETATM 4 O O B HOH A . . 7.100 8.100 9.100 1.00 20.00 9 HOH B O 1
ATOM 5 N N . GLY A 2 ? 1 2 3 1.0 1.0 6 GLY B N 2
#
_other.text
;a 'quoted' "text"
 ;not a close
;
_other.dot .
"""


def test_atom_site_columns(tmp_path):
    path = tmp_path / "x.cif"
    path.write_text(CIF)
    t = read_cif(path)
    assert len(t) == 3  # model 1 only; the second altloc of the water dropped
    assert t.chain_id.tolist() == ["B", "B", "B"]  # author ids
    assert t.res_id.tolist() == [5, 5, 9]
    assert t.atom_name.tolist() == ["N", "C1'", "O"]
    assert t.ins_code.tolist() == ["", "A", ""]
    assert t.hetero.tolist() == [False, False, True]
    assert t.coord[1].tolist() == [
        4.0,
        5.0,
        6.0,
    ]  # the (2) standard uncertainty is dropped
    assert np.isnan(t.b_factor[1]) or t.b_factor[1] == 0.0
    assert t.occupancy.tolist() == pytest.approx([1.0, 0.5, 1.0])


def test_model_selection_and_text_fields(tmp_path):
    path = tmp_path / "x.cif"
    path.write_text(CIF)
    assert read_cif(path, model=2).res_id.tolist() == [6]
    block = read_cif_block(CIF.encode())
    assert block.text("other", "text") == "a 'quoted' \"text\"\n ;not a close"
    assert block.text("other", "dot") == "."
    assert block.floats("cell", "length_a")[0] == 10.0


def test_multiple_blocks_crlf_and_gzip(tmp_path):
    text = CIF.replace("\n", "\r\n") + "data_two\n_x.y 1\n"
    path = tmp_path / "x.cif.gz"
    with gzip.open(path, "wt", newline="") as handle:
        handle.write(text)
    assert len(read_cif(path)) == 3
    assert read_cif_block(text.encode(), block=1).name == "two"


def test_cif_and_pdb_round_trip(tmp_path):
    src = tmp_path / "x.cif"
    src.write_text(CIF)
    t = read_cif(src)
    write_cif(tmp_path / "y.cif", t)
    again = read_cif(tmp_path / "y.cif")
    assert np.array_equal(again.coord, t.coord)
    assert again.atom_name.tolist() == t.atom_name.tolist()
    assert again.ins_code.tolist() == t.ins_code.tolist()
    write_pdb(tmp_path / "y.pdb", t)
    back = read_pdb(tmp_path / "y.pdb")
    assert np.abs(back.coord - t.coord).max() < 1e-3
    assert back.atom_name.tolist() == t.atom_name.tolist()
    assert back.res_id.tolist() == t.res_id.tolist()


@pytest.mark.parametrize("n", [511, 512, 513, 1024, 1025, 2048, 2049, 5000])
def test_interner_growth(tmp_path, n):
    """Columns whose distinct-string count crosses the interner's table growth points."""
    names = [f"X{i}" for i in range(n)]
    chains = [f"c{i % 700}" for i in range(n)]
    header = (
        "data_g\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n"
    )
    rows = [
        f"ATOM {i + 1} C {names[i]} . ALA A {i + 1} ? 1.0 2.0 3.0 1.0 1.0 {i + 1} ALA {chains[i]} {names[i]} 1\n"
        for i in range(n)
    ]
    path = tmp_path / "g.cif"
    path.write_text(header + "".join(rows))
    t = read_cif(path)
    assert len(t) == n
    assert t.atom_name.tolist() == names
    assert t.chain_id.tolist() == chains
