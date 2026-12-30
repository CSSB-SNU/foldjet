"""Smoke test of an INSTALLED foldjet wheel: where the native libraries come from, and a small run of each.

usage (clean venv, outside the source tree):  python -I tools/native_wheel_smoke.py [source_tree_to_exclude]
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

import foldjet.data.structure._lib as L
from foldjet.data.structure import (
    cifdict,
    geom,
    read_cif,
    read_pdb,
    write_cif,
    write_pdb,
)

CIF = """data_x
#
_entry.id x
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
ATOM 2 C CA . ALA A 1 ? 2.000 2.500 3.100 1.00 11.00 5 ALA B CA 1
ATOM 3 C C . ALA A 1 ? 3.000 3.000 3.500 1.00 12.00 5 ALA B C 1
"""


def main() -> None:
    root = Path(L.__file__).resolve().parent
    assert "site-packages" in str(root), root
    for arg in sys.argv[1:]:
        assert not root.is_relative_to(Path(arg).resolve()), (
            f"loaded from the source tree {arg}"
        )
    level = L.native_level()
    maps = Path("/proc/self/maps").read_text()
    loaded = sorted(
        {
            line.split()[-1]
            for line in maps.splitlines()
            if "libfj" in line or "/_native/lib" in line
        }
    )
    assert loaded and all(str(root / "_native") in p for p in loaded), loaded
    print("foldjet.data.structure._lib:", L.__file__)
    print("level:", level, "| io.native_level honoured via _order()")
    for p in loaded:
        print("mapped:", p)

    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "a.cif")
        src.write_text(CIF)
        t = read_cif(src)
        write_cif(Path(d, "b.cif"), t)
        assert len(read_cif(Path(d, "b.cif"))) == 3
        write_pdb(Path(d, "b.pdb"), t)
        t2 = read_pdb(Path(d, "b.pdb"))
        assert len(t) == len(t2) == 3
        print("read_cif/write_cif/read_pdb/write_pdb ok,", len(t), "atoms")
    parsed = cifdict.parse(CIF)
    text = cifdict.write(parsed)
    assert cifdict.parse(text) == parsed
    print("cifdict parse/write round trip ok,", len(parsed), "keys")
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 30, (500, 3)).astype(np.float32)
    cl = geom.CellList(xyz, 4.0)
    a = cl.get_atoms(xyz[:10], 4.0)
    brute = [np.flatnonzero(((xyz - xyz[i]) ** 2).sum(1) <= 16.0) for i in range(10)]
    for row, ref in zip(a, brute, strict=False):
        assert np.array_equal(np.sort(row[row >= 0]), ref)
    kd = geom.KDTree(xyz)
    r = kd.query_radius(xyz[:10], 4.0)
    assert all(np.array_equal(np.sort(x), y) for x, y in zip(r, brute, strict=False))
    print("geom CellList / KDTree equal to brute force, lib:", geom._lib()._name)


if __name__ == "__main__":
    main()
