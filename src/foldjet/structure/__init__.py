"""Structure I/O for the design paths: native mmCIF / PDB reader and writer, ``AtomTable``.

No biotite, atomworks or gemmi: the parsing and formatting are the C++ in ``_native``.
"""

from foldjet.structure import compat
from foldjet.structure.cif import CIFBlock, CIFCategory, CIFFile
from foldjet.structure.io import (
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
from foldjet.structure.table import AtomTable

__all__ = [
    "AtomTable",
    "CIFBlock",
    "CIFCategory",
    "CIFFile",
    "CifBlock",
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
