"""Atom-name layouts of the dense graph.

``DENSE_ATOM`` gives, per polymer residue type, the atom names of its dense
slots (at most 24). Each is the residue's heavy atoms in wwPDB Chemical
Component Dictionary order: for an amino acid without the C-terminal OXT, for a
nucleotide with the 5' OP3. Unknown residue types have no slots.

``ATOM37`` is the fixed 37-name amino-acid atom order of AlphaFold 2
(Apache-2.0), which the confidence head's atom-name encoding follows.
"""

from foldjet.data.constants import residue_names as _res

N, CA, C, O, CB = "N", "CA", "C", "O", "CB"
C1PRIME, C3PRIME, C4PRIME = "C1'", "C3'", "C4'"

# Side-chain heavy atoms after N CA C O, in CCD order.
_SIDE_CHAINS = {
    _res.ALA: "CB",
    _res.ARG: "CB CG CD NE CZ NH1 NH2",
    _res.ASN: "CB CG OD1 ND2",
    _res.ASP: "CB CG OD1 OD2",
    _res.CYS: "CB SG",
    _res.GLN: "CB CG CD OE1 NE2",
    _res.GLU: "CB CG CD OE1 OE2",
    _res.GLY: "",
    _res.HIS: "CB CG ND1 CD2 CE1 NE2",
    _res.ILE: "CB CG1 CG2 CD1",
    _res.LEU: "CB CG CD1 CD2",
    _res.LYS: "CB CG CD CE NZ",
    _res.MET: "CB CG SD CE",
    _res.PHE: "CB CG CD1 CD2 CE1 CE2 CZ",
    _res.PRO: "CB CG CD",
    _res.SER: "CB OG",
    _res.THR: "CB OG1 CG2",
    _res.TRP: "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
    _res.TYR: "CB CG CD1 CD2 CE1 CE2 CZ OH",
    _res.VAL: "CB CG1 CG2",
}

# Phosphate and sugar, then the base, in CCD order; DNA lacks O2'.
_RIBOSE = "OP3 P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1'"
_DEOXYRIBOSE = _RIBOSE.replace(" O2'", "")
_BASES = {
    "A": "N9 C8 N7 C5 C6 N6 N1 C2 N3 C4",
    "G": "N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4",
    "C": "N1 C2 O2 N3 C4 N4 C5 C6",
    "U": "N1 C2 O2 N3 C4 O4 C5 C6",
    "T": "N1 C2 O2 N3 C4 O4 C5 C7 C6",
}


def _names(*parts: str) -> tuple[str, ...]:
    return tuple(" ".join(parts).split())


DENSE_ATOM: dict[str, tuple[str, ...]] = {
    **{code: _names("N CA C O", side) for code, side in _SIDE_CHAINS.items()},
    _res.UNK: (),
    **{base: _names(_RIBOSE, _BASES[base]) for base in "ACGU"},
    _res.UNK_RNA: (),
    **{"D" + base: _names(_DEOXYRIBOSE, _BASES[base]) for base in "ACGT"},
    _res.UNK_DNA: (),
}
DENSE_ATOM_ORDER: dict[str, dict[str, int]] = {
    code: {name: slot for slot, name in enumerate(names)}
    for code, names in DENSE_ATOM.items()
}
DENSE_ATOM_NUM: int = max(map(len, DENSE_ATOM.values()))

ATOM37: tuple[str, ...] = _names(
    "N CA C CB O CG CG1 CG2 OG OG1 SG CD CD1 CD2 ND1 ND2 OD1 OD2 SD CE CE1 CE2",
    "CE3 NE NE1 NE2 OE1 OE2 CH2 NH1 NH2 OH CZ CZ2 CZ3 NZ OXT",
)
ATOM37_ORDER: dict[str, int] = {name: i for i, name in enumerate(ATOM37)}
