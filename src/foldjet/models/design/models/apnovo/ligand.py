"""Fixed-ligand features: one token per heavy atom, from a chemical-component record (CCD) -- atom order, element token, formal charge, RDKit hybridisation.

The token vocabulary (21 residue types, then 43 ligand elements by descending PDB frequency) is the model's own; the rest is the component record's content.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from foldjet.models.design.models.apnovo import mmcif

NUM_PROTEIN_TYPES = 21
INCLUDED_ELEMENTS = [
    "C",
    "O",
    "N",
    "P",
    "S",
    "Mg",
    "Zn",
    "Ca",
    "Fe",
    "F",
    "Cl",
    "Mn",
    "K",
    "Ni",
    "Cu",
    "Br",
    "Co",
    "Cd",
    "Hg",
    "As",
    "B",
    "I",
    "Pt",
    "Mo",
    "Be",
    "Al",
    "Ba",
    "Ru",
    "V",
    "Cs",
    "Xe",
    "Se",
    "W",
    "Au",
    "Gd",
    "Yb",
    "Li",
    "Ir",
    "Rb",
    "Y",
    "Pb",
    "Os",
    "Ag",
    "Tl",
    "U",
    "Sm",
    "Pr",
    "Tb",
    "Rh",
    "Si",
    "Kr",
    "Pd",
    "Re",
    "Eu",
    "Ta",
    "Te",
    "Ar",
    "La",
    "Lu",
    "Cr",
    "Ga",
    "Ho",
    "Sb",
    "Sn",
    "Zr",
    "Ce",
    "Er",
    "Ti",
    "Na",
    "Th",
    "Bi",
    "Hf",
    "In",
    "Am",
    "Cf",
    "Cm",
    "Dy",
    "Pu",
    "Sc",
    "Sr",
]
ATOMIC_NUMBER = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20,
    "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "As": 33, "Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39,
    "Zr": 40, "Mo": 42, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50, "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58, "Pr": 59,
    "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Yb": 70, "Lu": 71, "Hf": 72, "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80,
    "Tl": 81, "Pb": 82, "Bi": 83, "Th": 90, "U": 92, "Pu": 94, "Am": 95, "Cm": 96, "Cf": 98,
}  # fmt: skip
ELEMENT_TOKEN = {
    ATOMIC_NUMBER[e]: NUM_PROTEIN_TYPES + i for i, e in enumerate(INCLUDED_ELEMENTS)
}  # atomic number -> aatype token (unknown elements: token 0)


@dataclass
class LigandAtoms:
    names: list[str]  # heavy atoms, alphabetical
    xyz: np.ndarray  # [n, 3] observed coordinates (0 where missing)
    mask: np.ndarray  # [n] observed
    charge: np.ndarray  # [n] int32 formal charge
    hybridization: np.ndarray  # [n] int32 (RDKit type; 0 unspecified)
    aatype: np.ndarray  # [n] element token


class ComponentSource:
    """Chemical-component records, in upstream's order: a ``components.cif(.gz)`` (the wwPDB file) if one was given, else FoldJet's CCD database, and only for a code neither of them knows the input file's own ``chem_comp`` SMILES and ``chem_comp_atom`` table.

    The order matters for a file that writes its own table for a code the CCD also
    has: the CCD entry wins, as it does upstream, so the component is the one that
    code names rather than the one the file happens to hold.
    """

    def __init__(
        self,
        own: dict[str, dict[str, list[str]]] | None = None,
        components: str | Path | None = None,
    ) -> None:
        self.own = own or {}
        self.components = Path(components) if components else None
        self._cache: dict[str, dict[str, list[str]]] = {}

    def for_file(self, own: dict[str, dict[str, list[str]]]) -> ComponentSource:
        """A copy of this source for one file: its records, plus that file's own tables.

        A reader is handed a source and reads a file, and both carry records. Building
        a second source from the given one's component path, as the reader used to,
        dropped everything else it held -- its cache, and anything a caller had taught
        it. A copy keeps those and keeps one file's ``_chem_comp`` tables out of the
        next file's, which one shared source would not.
        """
        clone = copy.copy(self)
        clone.own = {**own, **self.own}
        clone._cache = dict(self._cache)
        return clone

    def record(self, code: str) -> dict[str, list[str]]:
        if code in self._cache:
            return self._cache[code]
        # upstream's order: the wwPDB component first, then (components it does not know) the SMILES of the input file's own _chem_comp table
        block = None
        if self.components is not None:
            block = mmcif.read_blocks(self.components, {code}).get(code)
        if block is None:
            block = self._database_record(code)
        own = self.own.get(code, {})
        if block is None and own.get("_chem_comp.pdbx_smiles", ["?"])[0] not in (
            "?",
            ".",
            "",
        ):
            block = record_from_smiles(own["_chem_comp.pdbx_smiles"][0])
        if block is None and "_chem_comp_atom.atom_id" in own:
            block = own
        if block is None or "_chem_comp_atom.atom_id" not in block:
            message = f"no chemical-component record for ligand {code}: pass --ccd <components.cif[.gz]> (the wwPDB file) or use an input file whose _chem_comp table carries its pdbx_smiles"
            raise ValueError(message)
        self._cache[code] = block
        return block

    @staticmethod
    def _database_record(code: str):  # noqa: ANN205
        try:
            from foldjet.data.ccd.database import CCDDatabase
            from foldjet.runtime import paths

            root = paths.ccd_db()
            if not (root / "manifest.json").exists():
                return None
            return dict(CCDDatabase(root).component_records[code])
        except Exception:  # noqa: BLE001
            return None


def record_from_smiles(smiles: str) -> dict[str, list[str]] | None:
    """A component record from a SMILES string (components outside the wwPDB dictionary): atoms named ``{ELEMENT}{n}`` in the order of RDKit's atom list (``C1, C2, ... O1``),
    formal charges, and the hybridisation RDKit assigns while sanitising; the heavy atoms are then ordered by name.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        message = f"cannot build a molecule from the SMILES {smiles!r}"
        raise ValueError(message)
    counts: dict[str, int] = {}
    ids, symbols, charges, hyb = [], [], [], []
    kinds = Chem.HybridizationType
    table = {
        kinds.S: 1,
        kinds.SP: 2,
        kinds.SP2: 3,
        kinds.SP3: 4,
        kinds.SP3D: 5,
        kinds.SP3D2: 6,
        kinds.OTHER: 7,
    }
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        counts[sym] = counts.get(sym, 0) + 1
        ids.append(f"{sym.upper()}{counts[sym]}")
        symbols.append(sym)
        charges.append(str(atom.GetFormalCharge()))
        hyb.append(str(table.get(atom.GetHybridization(), 0)))
    return {
        "_chem_comp_atom.atom_id": ids,
        "_chem_comp_atom.type_symbol": symbols,
        "_chem_comp_atom.charge": charges,
        "_apn.hybridization": hyb,
    }


def split_components(block: dict[str, list[str]]) -> dict[str, dict[str, list[str]]]:
    """Per-component records of one data block of an input file: its ``_chem_comp`` rows (SMILES) and ``_chem_comp_atom`` / ``_chem_comp_bond`` loops."""
    out: dict[str, dict[str, list[str]]] = {}
    for comp, smiles in zip(
        block.get("_chem_comp.id", []),
        block.get("_chem_comp.pdbx_smiles", []),
        strict=False,
    ):
        out.setdefault(comp, {})["_chem_comp.pdbx_smiles"] = [smiles]
    for category in ("_chem_comp_atom", "_chem_comp_bond"):
        ids = block.get(f"{category}.comp_id")
        if not ids:
            continue
        for key, values in block.items():
            if key.startswith(category + ".") and len(values) == len(ids):
                for comp, value in zip(ids, values, strict=True):
                    out.setdefault(comp, {}).setdefault(key, []).append(value)
    return out


def heavy_atom_names(block: dict[str, list[str]]) -> list[str]:
    return sorted(
        n
        for n, t in zip(
            block["_chem_comp_atom.atom_id"],
            block["_chem_comp_atom.type_symbol"],
            strict=True,
        )
        if t.upper() not in ("H", "D")
    )


def hybridizations(block: dict[str, list[str]], names: list[str]) -> np.ndarray:
    """RDKit hybridisation of each heavy atom (``names`` order) of the component; zeros where RDKit cannot build the molecule."""
    from rdkit import Chem

    if "_apn.hybridization" in block:
        given = dict(
            zip(
                block["_chem_comp_atom.atom_id"],
                (int(v) for v in block["_apn.hybridization"]),
                strict=True,
            )
        )
        return np.array([given[n] for n in names], np.int32)
    atoms = block["_chem_comp_atom.atom_id"]
    symbols = [t.capitalize() for t in block["_chem_comp_atom.type_symbol"]]
    charges = [
        int(c) if c not in ("?", ".") else 0
        for c in block.get("_chem_comp_atom.charge", ["0"] * len(atoms))
    ]
    symbols = ["H" if s == "D" else s for s in symbols]
    mol = Chem.RWMol()
    for name, sym, chg in zip(atoms, symbols, charges, strict=True):
        atom = Chem.Atom("*" if sym == "X" else sym)
        atom.SetNoImplicit(True)
        atom.SetProp("atom_name", name)
        atom.SetFormalCharge(chg)
        mol.AddAtom(atom)
    index = {n: i for i, n in enumerate(atoms)}
    order = {
        "SING": Chem.BondType.SINGLE,
        "DOUB": Chem.BondType.DOUBLE,
        "TRIP": Chem.BondType.TRIPLE,
    }
    a1, a2 = (
        block.get("_chem_comp_bond.atom_id_1", []),
        block.get("_chem_comp_bond.atom_id_2", []),
    )
    value = block.get("_chem_comp_bond.value_order", [])
    aromatic = block.get("_chem_comp_bond.pdbx_aromatic_flag", ["N"] * len(a1))
    try:
        for x, y, v, ar in zip(a1, a2, value, aromatic, strict=True):
            mol.AddBond(index[x], index[y], order[v])
            mol.GetBondWithIdx(mol.GetNumBonds() - 1).SetIsAromatic(ar == "Y")
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        sort = sorted(
            range(mol.GetNumAtoms()),
            key=lambda i: mol.GetAtomWithIdx(i).GetProp("atom_name"),
        )
        mol = Chem.RenumberAtoms(mol, sort)
        mol = Chem.RemoveHs(mol)
        mol = Chem.RemoveAllHs(mol)
    except (
        ValueError,
        KeyError,
        RuntimeError,
        Chem.KekulizeException,
        Chem.AtomValenceException,
    ):
        return np.zeros(len(names), np.int32)
    kinds = Chem.HybridizationType
    table = {
        kinds.S: 1,
        kinds.SP: 2,
        kinds.SP2: 3,
        kinds.SP3: 4,
        kinds.SP3D: 5,
        kinds.SP3D2: 6,
        kinds.OTHER: 7,
    }
    got = {
        a.GetProp("atom_name"): table.get(a.GetHybridization(), 0)
        for a in mol.GetAtoms()
    }
    return np.array([got.get(n, 0) for n in names], np.int32)


def ligand_atoms(
    code: str, observed: dict[str, np.ndarray], block: dict[str, list[str]]
) -> LigandAtoms:
    """``observed`` maps atom name -> xyz of the chain in the input structure; atoms are matched by exact name, then by an unambiguous upper-cased name."""
    names = heavy_atom_names(block)
    elements = {
        n: t.capitalize()
        for n, t in zip(
            block["_chem_comp_atom.atom_id"],
            block["_chem_comp_atom.type_symbol"],
            strict=True,
        )
    }
    charges = dict(
        zip(
            block["_chem_comp_atom.atom_id"],
            block.get("_chem_comp_atom.charge", ["0"] * len(elements)),
            strict=True,
        )
    )
    upper: dict[str, list[str]] = {}
    for n in names:
        upper.setdefault(n.upper(), []).append(n)
    xyz = np.zeros((len(names), 3), np.float32)
    mask = np.zeros(len(names), np.int32)
    position = {n: i for i, n in enumerate(names)}
    for atom, pos in observed.items():
        if atom in position:
            i = position[atom]
        elif len(upper.get(atom.upper(), [])) == 1:
            i = position[upper[atom.upper()][0]]
        else:
            continue
        xyz[i], mask[i] = pos, 1
    z = [ATOMIC_NUMBER.get(elements[n], -1) for n in names]
    aatype = np.array([ELEMENT_TOKEN.get(v, 0) for v in z], np.int32)
    charge = np.array(
        [int(float(charges[n])) if charges[n] not in ("?", ".") else 0 for n in names],
        np.int32,
    )
    return LigandAtoms(names, xyz, mask, charge, hybridizations(block, names), aatype)
