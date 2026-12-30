"""``select_pair`` reads a CIF through the native table (no biotite / AtomArray.from_table) and picks the interface pair."""

from __future__ import annotations

from foldjet.models.design.models.pxdesign import data

_HEADER = (
    "data_t\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
    "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
    "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
    "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n"
    "_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n"
)


def _chain(rows: list[str], chain: str, n: int, y: float) -> None:
    for r in range(1, n + 1):
        for k, name in enumerate(("N", "CA", "C", "O")):
            i = len(rows) + 1
            rows.append(
                f"ATOM {i} {name[0]} {name} . ALA {chain} {r} ? {3.8 * r + 0.3 * k:.3f} {y + 0.4 * k:.3f} 0.000 1.00 10.00"
                f" {r} ALA {chain} {name} 1"
            )


def test_select_pair_reads_the_native_table(tmp_path):
    rows: list[str] = []
    _chain(rows, "A", 60, 0.0)
    _chain(rows, "B", 40, 4.0)
    cif = tmp_path / "x.cif"
    cif.write_text(_HEADER + "\n".join(rows) + "\n#\n")
    pair = data.select_pair(cif, 0)
    assert pair is not None
    target, binder, crop, hotspots, window = pair
    assert (target, binder) == ("A", "B")
    assert window == (1, 40)
    assert crop.startswith("1-")
    assert len(hotspots) == 3


def test_a_single_chain_has_no_pair(tmp_path):
    rows: list[str] = []
    _chain(rows, "A", 60, 0.0)
    cif = tmp_path / "y.cif"
    cif.write_text(_HEADER + "\n".join(rows) + "\n#\n")
    assert data.select_pair(cif, 0) is None
