"""Residue-type vocabulary of the dense graph.

The released checkpoints index residue types with one fixed 31-entry
vocabulary: the 20 amino acids in alphabetical order of their three-letter
CCD codes (the AlphaFold 2 ``restypes`` order), the unknown amino acid, the
MSA gap, the four ribonucleotides, the four deoxyribonucleotides and the
unknown nucleotide. Every name here is a wwPDB Chemical Component Dictionary
code, except the gap ``-``.
"""

import functools
import json
from pathlib import Path

# The 20 standard amino acids, by CCD code, and their one-letter codes.
_AMINO_ACIDS = (
    ("ALA", "A"), ("ARG", "R"), ("ASN", "N"), ("ASP", "D"), ("CYS", "C"),
    ("GLN", "Q"), ("GLU", "E"), ("GLY", "G"), ("HIS", "H"), ("ILE", "I"),
    ("LEU", "L"), ("LYS", "K"), ("MET", "M"), ("PHE", "F"), ("PRO", "P"),
    ("SER", "S"), ("THR", "T"), ("TRP", "W"), ("TYR", "Y"), ("VAL", "V"),
)  # fmt: skip

PROTEIN_TYPES: tuple[str, ...] = tuple(code for code, _ in _AMINO_ACIDS)
(ALA, ARG, ASN, ASP, CYS, GLN, GLU, GLY, HIS, ILE) = PROTEIN_TYPES[:10]
(LEU, LYS, MET, PHE, PRO, SER, THR, TRP, TYR, VAL) = PROTEIN_TYPES[10:]

UNK = "UNK"  # unknown amino acid
GAP = "-"  # MSA gap
A, C, G, U = "A", "C", "G", "U"  # ribonucleotides
DA, DC, DG, DT = "DA", "DC", "DG", "DT"  # deoxyribonucleotides
UNK_RNA = "N"  # unknown nucleotide (the one the vocabulary carries)
UNK_DNA = "DN"  # unknown deoxyribonucleotide (dense layout only)

PROTEIN_TYPES_ONE_LETTER: tuple[str, ...] = tuple(one for _, one in _AMINO_ACIDS)
PROTEIN_TYPES_ONE_LETTER_WITH_UNKNOWN_AND_GAP: tuple[str, ...] = (
    *PROTEIN_TYPES_ONE_LETTER,
    "X",
    GAP,
)
PROTEIN_COMMON_ONE_TO_THREE: dict[str, str] = {one: code for code, one in _AMINO_ACIDS}

# Nucleotides in vocabulary order: purine before pyrimidine, RNA before DNA.
NUCLEIC_TYPES: tuple[str, ...] = (A, G, C, U, DA, DG, DC, DT)

#: The checkpoint vocabulary (31 entries).
POLYMER_TYPES_WITH_UNKNOWN_AND_GAP: tuple[str, ...] = (
    *PROTEIN_TYPES,
    UNK,
    GAP,
    *NUCLEIC_TYPES,
    UNK_RNA,
)
POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP: int = len(POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)

RNA_TYPES: tuple[str, ...] = (A, G, C, U)
DNA_ONE_TO_CCD: dict[str, str] = {"A": DA, "G": DG, "C": DC, "T": DT}


@functools.cache
def _one_letter_codes() -> dict[str, str]:
    path = Path(__file__).with_name("one_letter_codes.json")
    return json.loads(path.read_text())["one_letter"]


def one_letter(code: str, default: str) -> str:
    """Return the one-letter code of a CCD component (``default`` if it has none).

    The table (``one_letter_codes.json``) is AlphaFold 3's (Apache-2.0); the
    released checkpoints' MSA query rows follow it.
    """
    return _one_letter_codes().get(code, default)
