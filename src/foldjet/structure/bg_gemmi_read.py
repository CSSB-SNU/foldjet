"""Reading side of the gemmi emulation (stub, filled in the next commit)."""
from foldjet.structure.bg_gemmi import NotImplementedInCompat


def read_structure(*a, **k):
    raise NotImplementedInCompat("gemmi.read_structure")


def make_structure_from_block(*a, **k):
    raise NotImplementedInCompat("gemmi.make_structure_from_block")


def align_sequence_to_polymer(*a, **k):
    raise NotImplementedInCompat("gemmi.align_sequence_to_polymer")


class AlignmentScoring:
    pass
