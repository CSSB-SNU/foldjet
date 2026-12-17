"""Reference conformers: per-residue RDKit (ETKDGv3) coordinates and atom features.

Every residue of the token atoms gets one conformer: built from its CCD entry
(hydrogens kept, atoms sorted by name) or, for a SMILES ligand, from the SMILES with
explicit hydrogens and graph-derived names. If RDKit cannot embed it, the CCD ideal
coordinates (model coordinates where those are unknown) stand in. The conformer is
centred, randomly rotated and translated. Seeds and augmentations come, in residue
order, from one ``numpy.random.RandomState``.
"""

from __future__ import annotations

import collections
import datetime
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem

from foldjet.data.constants import residue_names
from foldjet.data.featurise.layout import AtomLayout, compute_gather_idxs, convert
from foldjet.data.featurise.structure import (
    NON_POLYMER_CHAIN_TYPES,
    NUCLEIC_ACID_CHAIN_TYPES,
    PEPTIDE_CHAIN_TYPES,
)
from foldjet.data.featurise.tokens import PaddingShapes, pad_to


class _NoUffTyper(logging.Filter):
    """Drop RDKit's UFFTYPER messages (metals such as Zn+2 have no UFF atom type)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "UFFTYPER" not in record.getMessage()


# The messages are harmless and fill the terminal of a correct run; every other RDKit
# message, errors included, stays visible (through Python's logging).
RDLogger.DisableLog("rdApp.warning")
rdBase.LogToPythonLogger()
logging.getLogger("rdkit").addFilter(_NoUffTyper())

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from foldjet.data.featurise.ccd import ChemCompEntry, ChemComps

_LOG = logging.getLogger(__name__)
#: residues whose intra-residue bonds are not added to the ligand-ligand bonds
STANDARD_RESIDUES = frozenset(
    {
        *residue_names.PROTEIN_TYPES,
        residue_names.UNK,
        *residue_names.NUCLEIC_TYPES,
        residue_names.UNK_RNA,
        residue_names.UNK_DNA,
    }
)
_BOND_TYPES = {
    "SING": Chem.BondType.SINGLE,
    "DOUB": Chem.BondType.DOUBLE,
    "TRIP": Chem.BondType.TRIPLE,
}
_BOND_NAMES = {v: k for k, v in _BOND_TYPES.items()}
_BOND_STEREO = {
    Chem.BondStereo.STEREONONE: "N",
    Chem.BondStereo.STEREOE: "E",
    Chem.BondStereo.STEREOZ: "Z",
    Chem.BondStereo.STEREOCIS: "Z",
    Chem.BondStereo.STEREOTRANS: "E",
}
_TABLE = Chem.GetPeriodicTable()
ATOMIC_NUMBER = {_TABLE.GetElementSymbol(z): z for z in range(1, 119)} | {"D": 1}
_ATOM = "_chem_comp_atom."
_BOND = "_chem_comp_bond."


class MolError(ValueError):
    """A CCD entry RDKit cannot turn into a molecule."""


def _pdb_atom_name(name: str, element: str) -> str:
    name, element = name.strip(), element.strip().upper()
    if len(name) == 1:
        return name.rjust(2).ljust(4)
    if len(name) == 2:  # noqa: PLR2004 - PDB atom-name columns
        return name.ljust(4) if name == element else name.center(4)
    if len(name) == 3:  # noqa: PLR2004 - PDB atom-name columns
        return name.ljust(4) if name[:2] == element else name.rjust(4)
    if len(name) == 4:  # noqa: PLR2004 - PDB atom-name columns
        return name
    message = f"Atom name `{name}` has more than four characters or is empty."
    raise ValueError(message)


def mol_from_ccd(entry: Mapping[str, Sequence[str]]) -> Chem.Mol:
    """Return the RDKit molecule of a CCD entry: hydrogens kept, atoms by name.

    Raises:
        MolError: the entry has no usable atoms, bonds or ideal coordinates, or
            RDKit cannot sanitize it.

    """
    try:
        names = list(entry[_ATOM + "atom_id"])
        elements = [t.capitalize() for t in entry[_ATOM + "type_symbol"]]
        charges = [int(c) for c in entry[_ATOM + "charge"]]
        leaving = entry.get(_ATOM + "pdbx_leaving_atom_flag", ["?"] * len(names))
        begins = entry.get(_BOND + "atom_id_1", [])
        ends = entry.get(_BOND + "atom_id_2", [])
        orders = [_BOND_TYPES[o] for o in entry.get(_BOND + "value_order", [])]
        aromatic = [
            {"Y": True, "N": False}[f]
            for f in entry.get(_BOND + "pdbx_aromatic_flag", [])
        ]
        residue_name = entry["_chem_comp.id"][0].rjust(3)
    except (KeyError, ValueError) as e:
        raise MolError from e
    mol = Chem.RWMol()
    index = {name: i for i, name in enumerate(names)}
    if len(index) != len(names):
        message = f"Duplicate atom names in CCD entry {residue_name.strip()}."
        raise AssertionError(message)
    try:
        for name, element, charge, flag in zip(
            names, elements, charges, leaving, strict=True
        ):
            atom = Chem.Atom("*" if element == "X" else element)
            atom.SetNoImplicit(True)  # noqa: FBT003 - RDKit API
            atom.SetProp("atom_name", name)
            atom.SetProp("atom_leaving_flag", flag)
            atom.SetFormalCharge(charge)
            info = Chem.AtomPDBResidueInfo()
            info.SetName(_pdb_atom_name(name, element))
            info.SetIsHeteroAtom(True)  # noqa: FBT003 - RDKit API
            info.SetResidueName(residue_name)
            info.SetResidueNumber(1)
            atom.SetPDBResidueInfo(info)
            mol.AddAtom(atom)
    except (ValueError, RuntimeError) as e:
        raise MolError from e
    for begin, end, order, flag in zip(begins, ends, orders, aromatic, strict=True):
        count = mol.AddBond(index[begin], index[end], order)
        mol.GetBondWithIdx(count - 1).SetIsAromatic(flag)
    try:
        xyz = [
            [float(v) for v in entry[_ATOM + f"pdbx_model_Cartn_{axis}_ideal"]]
            for axis in "xyz"
        ]
        conformer = Chem.Conformer(len(xyz[0]))
        for i, position in enumerate(zip(*xyz, strict=True)):
            conformer.SetAtomPosition(i, position)
    except (KeyError, ValueError) as e:
        raise MolError from e
    mol.UpdatePropertyCache(strict=False)
    try:
        mol.AddConformer(conformer)
        Chem.AssignStereochemistryFrom3D(mol)
        Chem.SanitizeMol(mol)
        order = sorted((a.GetProp("atom_name"), a.GetIdx()) for a in mol.GetAtoms())
        mol = Chem.RenumberAtoms(mol, [i for _, i in order])
    except (ValueError, Chem.KekulizeException, Chem.AtomValenceException) as e:
        raise MolError from e
    return mol


def name_atoms(mol: Chem.Mol, *, keep_existing: bool = False) -> Chem.Mol:
    """Return a copy whose unnamed atoms are named element + running count (C1, C2)."""
    mol = Chem.Mol(mol)
    taken = {
        a.GetProp("atom_name")
        for a in mol.GetAtoms()
        if a.HasProp("atom_name") and keep_existing
    }
    counts: collections.Counter[str] = collections.Counter()
    for atom in mol.GetAtoms():
        if not atom.HasProp("atom_name") or not keep_existing:
            element = atom.GetSymbol()
            while True:
                counts[element] += 1
                name = f"{element.upper()}{counts[element]}"
                if name not in taken:
                    break
            atom.SetProp("atom_name", name)
    return mol


def mol_to_ccd(mol: Chem.Mol, component_id: str) -> dict[str, list[str]]:
    """Return a CCD-like flat mapping of a molecule (hydrogens added, Kekulé form)."""
    mol = Chem.AddHs(Chem.Mol(mol))
    Chem.Kekulize(mol)
    ideal = None
    if mol.GetNumConformers() > 0:
        ideal = [
            [f"{x:.3f}" for x in row] for row in mol.GetConformer(0).GetPositions()
        ]
    out: dict[str, list[str]] = collections.defaultdict(list)
    out["data_"] = [component_id]
    out["_chem_comp.id"] = [component_id]
    mol = name_atoms(mol, keep_existing=True)
    for i, atom in enumerate(mol.GetAtoms()):
        out[_ATOM + "comp_id"].append(component_id)
        out[_ATOM + "atom_id"].append(atom.GetProp("atom_name"))
        out[_ATOM + "type_symbol"].append(atom.GetSymbol().upper())
        out[_ATOM + "charge"].append(str(atom.GetFormalCharge()))
        if ideal is not None:
            for axis, value in zip("xyz", ideal[i], strict=True):
                out[_ATOM + f"pdbx_model_Cartn_{axis}_ideal"].append(value)
    for bond in mol.GetBonds():
        out[_BOND + "comp_id"].append(component_id)
        out[_BOND + "atom_id_1"].append(bond.GetBeginAtom().GetProp("atom_name"))
        out[_BOND + "atom_id_2"].append(bond.GetEndAtom().GetProp("atom_name"))
        kind = bond.GetBondType()
        if kind == Chem.BondType.DATIVE:
            kind = Chem.BondType.SINGLE
        try:
            out[_BOND + "value_order"].append(_BOND_NAMES[kind])
            out[_BOND + "pdbx_stereo_config"].append(_BOND_STEREO[bond.GetStereo()])
        except KeyError as e:
            message = f"Unsupported bond {kind} in {component_id}."
            raise MolError(message) from e
        out[_BOND + "pdbx_aromatic_flag"].append("Y" if bond.GetIsAromatic() else "N")
    return dict(out)


def random_conformer(
    mol: Chem.Mol, seed: int, max_iterations: int | None
) -> Chem.Conformer | None:
    """Return one ETKDGv3 conformer, or None when embedding fails."""
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if max_iterations is not None:
        params.maxIterations = max_iterations
    copy = Chem.Mol(mol)
    try:
        return copy.GetConformer(AllChem.EmbedMolecule(copy, params))
    except ValueError:
        _LOG.warning("Failed to generate a conformer.")
        return None


def random_rotation(rng: np.random.RandomState) -> np.ndarray:
    """Return a random rotation matrix (Gram-Schmidt of two normal vectors)."""
    v0, v1 = rng.normal(size=(2, 3))
    e0 = v0 / np.maximum(1e-10, np.linalg.norm(v0))
    v1 = v1 - e0 * np.dot(v1, e0)
    e1 = v1 / np.maximum(1e-10, np.linalg.norm(v1))
    return np.stack([e0, e1, np.cross(e0, e1)])


def random_augmentation(
    positions: np.ndarray, rng: np.random.RandomState
) -> np.ndarray:
    """Return the positions centred, randomly rotated, then randomly translated."""
    centre = np.mean(positions, axis=0)
    rotation = random_rotation(rng)
    moved = np.einsum("ij,kj->ki", rotation, positions - centre)
    return moved + rng.normal(size=(3,))


def _ccd_positions(
    entry: Mapping[str, Sequence[str]], max_modified: datetime.date
) -> np.ndarray:
    """Return ideal coordinates; model ones if some are unknown and the entry is old."""
    n = len(entry[_ATOM + "atom_id"])
    if _ATOM + "pdbx_model_Cartn_x_ideal" in entry:
        pos = _xyz(entry, "pdbx_model_Cartn_{}_ideal")
    else:
        pos = np.array([["?", "?", "?"]] * n)
    if "?" in pos and "_chem_comp.pdbx_modified_date" in entry:
        dates = entry["_chem_comp.pdbx_modified_date"]
        if max(datetime.date.fromisoformat(d) for d in dates) < max_modified:
            pos = _xyz(entry, "model_Cartn_{}")
    if "?" in pos:
        pos[pos == "?"] = 0
    return np.array(pos, dtype=np.float32)


def _xyz(entry: Mapping[str, Sequence[str]], column: str) -> np.ndarray:
    """Return three coordinate columns as an ``(n, 3)`` string array."""
    axes = [entry[_ATOM + column.format(axis)] for axis in "xyz"]
    return np.array([list(t) for t in zip(*axes, strict=True)])


def reference(
    res_name: str,
    ccd: ChemComps,
    chem_comp: Mapping[str, ChemCompEntry],
    rng: np.random.RandomState,
    max_modified: datetime.date,
    max_iterations: int | None,
    *,
    embed: bool = True,
) -> tuple[dict[str, dict[str, Any]], Sequence[str] | None, Sequence[str] | None]:
    """Return per-atom features of one residue and its CCD bonds (from, dest).

    ``embed=False`` skips the RDKit embedding (the CCD coordinates stand in) but draws
    the same random numbers, so every later residue's conformer is unchanged.
    """
    entry = ccd.get(res_name)
    mol = None
    if entry:
        try:
            mol = mol_from_ccd(entry)
        except MolError:
            _LOG.warning("Failed to construct mol from ccd_cif for: %s", res_name)
    else:
        record = chem_comp.get(res_name)
        smiles = getattr(record, "pdbx_smiles", None)
        if not smiles:
            message = f"No CCD entry or SMILES for {res_name}."
            raise ValueError(message)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            message = (
                f"Failed to construct RDKit Mol for {res_name} from SMILES string:"
                f" {smiles} . A userCCD entry defines a molecule without SMILES."
            )
            raise ValueError(message)
        mol = name_atoms(Chem.AddHs(mol))
        entry = mol_to_ccd(mol, "fake_cif")
    conformer = None
    names: list[str] = []
    elements: list[int] = []
    charges: list[Any] = []
    pos: Any = []
    if mol is not None:
        seed = int(rng.randint(1, 1 << 31))
        conformer = random_conformer(mol, seed, max_iterations) if embed else None
        if conformer:
            for i, atom in enumerate(mol.GetAtoms()):
                names.append(atom.GetProp("atom_name"))
                elements.append(atom.GetAtomicNum())
                charges.append(atom.GetFormalCharge())
                p = conformer.GetAtomPosition(i)
                pos.append([p.x, p.y, p.z])
            pos = np.array(pos, dtype=np.float32)
    if conformer is None:
        names = list(entry[_ATOM + "atom_id"])
        charges = list(entry[_ATOM + "charge"])
        elements = [
            ATOMIC_NUMBER.get(t.capitalize(), 0) for t in entry[_ATOM + "type_symbol"]
        ]
        pos = _ccd_positions(entry, max_modified)
    pos = random_augmentation(pos, rng)
    features = {}
    for name in names:
        i = names.index(name)
        chars = pad_to(np.array([ord(ch) - 32 for ch in name], dtype=int), (4,))
        features[name] = {
            "positions": pos[i],
            "mask": 1,
            "element": elements[i],
            "charge": 0 if charges[i] == "?" else int(charges[i]),
            "atom_name_chars": chars,
        }
    return features, entry.get(_BOND + "atom_id_1"), entry.get(_BOND + "atom_id_2")


_BLANK = {
    "positions": np.zeros(3),
    "mask": 0,
    "element": 0,
    "charge": 0,
    "atom_name_chars": np.zeros(4),
}


def ref_structure(
    layout: AtomLayout,
    ccd: ChemComps,
    chem_comp: Mapping[str, ChemCompEntry],
    padding: PaddingShapes,
    rng: np.random.RandomState,
    *,
    max_modified: datetime.date = datetime.date.max,
    max_iterations: int | None = None,
    ligand_bonds: AtomLayout | None = None,
    embed_polymers: bool = True,
) -> tuple[dict[str, np.ndarray], AtomLayout | None]:
    """Return the ref_* features and the ligand-ligand bonds plus intra-residue ones.

    Intra-residue CCD bonds of non-standard residues join the ligand-ligand bonds.
    ``embed_polymers=False`` (the frames-only pass) gives polymer residues their CCD
    coordinates instead of an RDKit conformer: ``frames_mask`` never reads them, and
    the random stream, hence every ligand conformer, stays the same.
    """
    polymer_types = (*PEPTIDE_CHAIN_TYPES, *NUCLEIC_ACID_CHAIN_TYPES)
    shape = (padding.num_tokens, layout.shape[1])
    out = {
        "positions": np.zeros((*shape, 3), "float32"),
        "mask": np.zeros(shape, "bool"),
        "element": np.zeros(shape, "int32"),
        "charge": np.zeros(shape, "float32"),
        "atom_name_chars": np.zeros((*shape, 4), "int32"),
        "ref_space_uid": np.zeros(shape, "int32"),
    }
    names_all, chains_all, res_all = [], [], []
    conformations: dict[tuple[str, int], dict] = {}
    spaces: dict[tuple[str, int], int] = {}
    for idx in np.ndindex(layout.shape):
        chain_id = layout.chain_id[idx]
        res_id = layout.res_id[idx]
        res_name = layout.res_name[idx]  # pyright: ignore[reportOptionalSubscript]
        atom_name = layout.atom_name[idx]
        if not atom_name:
            ref = _BLANK
        else:
            if (chain_id, res_id) not in conformations:
                conf, begins, ends = reference(
                    res_name,
                    ccd,
                    chem_comp,
                    rng,
                    max_modified,
                    max_iterations,
                    embed=embed_polymers
                    or layout.chain_type is None
                    or layout.chain_type[idx] not in polymer_types,
                )
                conformations[chain_id, res_id] = conf
                if (
                    res_name not in STANDARD_RESIDUES
                    and begins is not None
                    and ends is not None
                ):
                    pairs = np.stack([begins, ends], axis=1, dtype=object)
                    names_all.append(pairs)
                    res_all.append(np.full_like(pairs, res_id, dtype=int))
                    chains_all.append(np.full_like(pairs, chain_id, dtype=object))
            conformation = conformations.get((chain_id, res_id), {atom_name: _BLANK})
            if atom_name not in conformation:
                _LOG.warning('Missing atom "%s" for CCD "%s"', atom_name, res_name)
            ref = conformation.get(atom_name, _BLANK)
        for key, value in ref.items():
            out[key][idx] = value
        space = (chain_id, res_id)
        if space not in spaces:
            spaces[space] = len(spaces)
        out["ref_space_uid"][idx] = spaces[space]
    bonds = ligand_bonds
    if names_all:
        names = np.concatenate(names_all, axis=0)
        res_ids = np.concatenate(res_all, axis=0)
        chain_ids = np.concatenate(chains_all, axis=0)
        if ligand_bonds is not None:
            names = np.concatenate([ligand_bonds.atom_name, names], axis=0)
            chain_ids = np.concatenate([ligand_bonds.chain_id, chain_ids], axis=0)
            res_ids = np.concatenate([ligand_bonds.res_id, res_ids], axis=0)
        bonds = AtomLayout(atom_name=names, chain_id=chain_ids, res_id=res_ids)
    features = {
        "ref_pos": out["positions"],
        "ref_mask": out["mask"],
        "ref_element": out["element"],
        "ref_charge": out["charge"],
        "ref_atom_name_chars": out["atom_name_chars"],
        "ref_space_uid": out["ref_space_uid"],
    }
    return features, bonds


_COLINEAR = 0.0937  # 1 - |cos| below this: the three atoms make no frame
_MIN_FRAME_ATOMS = 3


def frames_mask(
    all_tokens: AtomLayout,
    layout: AtomLayout,
    ref_pos: np.ndarray,
    ref_mask: np.ndarray,
    padding: PaddingShapes,
) -> np.ndarray:
    """Return which tokens have a frame: polymers always, ligand atoms if not colinear.

    A ligand atom's frame is it and its two nearest reference neighbours in the same
    residue (needs three atoms that are not colinear).
    """
    padded = layout.copy_and_pad_to((padding.num_tokens, layout.shape[1]))
    gather = compute_gather_idxs(source_layout=padded, target_layout=all_tokens)
    coords = convert(gather, ref_pos.astype(np.float32), layout_axes=(0, 1))
    mask = convert(gather, ref_mask.astype(bool), layout_axes=(0, 1))
    mask = mask & gather.gather_mask.astype(bool)
    out = []
    for idx, (chain_type, chain_id, res_id) in enumerate(
        zip(all_tokens.chain_type, all_tokens.chain_id, all_tokens.res_id, strict=True)  # pyright: ignore[reportArgumentType]
    ):
        if chain_type in PEPTIDE_CHAIN_TYPES or chain_type in NUCLEIC_ACID_CHAIN_TYPES:
            out.append(True)
            continue
        if chain_type not in NON_POLYMER_CHAIN_TYPES:
            out.append(False)
            continue
        (local,) = np.where(
            (all_tokens.chain_type == chain_type)
            & (all_tokens.chain_id == chain_id)
            & (all_tokens.res_id == res_id)
        )
        if len(local) < _MIN_FRAME_ATOMS:
            out.append(False)
            continue
        cost = np.linalg.norm(coords[idx] - coords[local], axis=-1)
        cost = cost + 1e8 * ~mask[local]
        cost = cost + 1e8 * (idx == local)
        nearest = local[np.argsort(cost, axis=0)]
        a, b, c = coords[np.array((nearest[0], idx, nearest[1]))]
        v1, v2 = a - b, c - b
        if np.isclose(np.linalg.norm(v1, axis=-1), 0) or np.isclose(
            np.linalg.norm(v2, axis=-1), 0
        ):
            colinear = True
        else:
            v1 = v1 / np.linalg.norm(v1, axis=-1)
            v2 = v2 / np.linalg.norm(v2, axis=-1)
            colinear = 1 - np.abs(np.einsum("...k,...k->...", v1, v2)) < _COLINEAR
        out.append(not colinear)
    return pad_to(np.array(out, dtype=bool), (padding.num_tokens,))
