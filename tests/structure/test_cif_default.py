"""The native CIF parser / writer is the default of ``foldjet.data.featurise.cif``; written files carry no wall clock."""

from foldjet.data.featurise import cif
from foldjet.data.structure import cif_out

TEXT = """data_X
#
_entry.id X
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.Cartn_x
ATOM 1 N N 1.000
ATOM 2 C 'C A' 2.500
#
"""


def test_parse_and_write_are_the_native_ones():
    block = cif.parse(TEXT)
    assert type(block).__name__ == "LazyCifDict"
    assert dict(block.items()) == cif.parse_python(TEXT)
    assert cif.write(block) == cif.write_python(cif.parse_python(TEXT))
    assert set(cif.parse_blocks(TEXT)) == {"X"}


def test_the_entry_date_and_time_are_constants():
    assert cif_out.ENTRY_DATE == "1970-01-01"
    assert cif_out.ENTRY_TIME == "00:00:00"
