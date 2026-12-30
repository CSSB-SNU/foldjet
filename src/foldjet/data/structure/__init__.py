"""Structure I/O for the design paths: native mmCIF / PDB reader and writer, ``AtomTable``.

No biotite, atomworks or gemmi: the parsing and formatting are the C++ in ``_native``.
"""

from foldjet.data.structure import compat
from foldjet.data.structure.cif import CIFBlock, CIFCategory, CIFFile
from foldjet.data.structure.io import (
    CifBlock,
    cif_bytes,
    pdb_bytes,
    read_cif,
    read_cif_block,
    read_pdb,
    read_structure_file,
    write_cif,
    write_pdb,
)
from foldjet.data.structure.table import AtomTable, build_atom_table

__all__ = [
    "AtomTable",
    "CIFBlock",
    "CIFCategory",
    "CIFFile",
    "CifBlock",
    "build_atom_table",
    "cif_bytes",
    "compat",
    "pdb_bytes",
    "read_cif",
    "read_cif_block",
    "read_pdb",
    "read_structure_file",
    "write_cif",
    "write_pdb",
]
