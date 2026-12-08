"""From a fold query to the atoms the model predicts.

``assemble`` builds a minimal structure (one representative atom per residue, plus
every atom a requested bond names), cleans it, reads the polymer-ligand and
ligand-ligand bonds off it, and expands every residue to its full heavy-atom list
(the CCD's, or RDKit's for a SMILES ligand) with linking atoms dropped: the flat
output layout and an empty output structure with the same atoms.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from foldjet.data.constants import residue_names
from foldjet.data.featurise import ccd as chem
from foldjet.data.featurise.layout import (
    AtomLayout,
    compute_gather_idxs,
    empty_bonds,
    fill_in_optional_fields,
)
from foldjet.data.featurise.query import (
    DnaChain,
    FoldInput,
    Ligand,
    ProteinChain,
    RnaChain,
)
from foldjet.data.featurise.structure import (
    BRANCHED_CHAIN,
    COVALENT_BOND,
    DNA_CHAIN,
    LIGAND_CHAIN_TYPES,
    NON_POLYMER_CHAIN,
    NUCLEIC_ACID_CHAIN_TYPES,
    POLYMER_CHAIN_TYPES,
    PROTEIN_CHAIN,
    RNA_CHAIN,
    WATER,
    Structure,
    _objects,
    from_atoms,
    int_id_to_str_id,
    str_id_to_int_id,
)

if TYPE_CHECKING:
    from collections.abc import Collection

GLYCAN_BOND_THRESHOLD = 1.7  # Å, bonds of glycans when finding leaving atoms
BOND_THRESHOLD = 2.4  # Å
UNKNOWN_TYPES = (residue_names.UNK, residue_names.UNK_RNA, residue_names.UNK_DNA, "UNL")


@dataclasses.dataclass(frozen=True)
class Assembly:
    """The cleaned input structure, its inter-residue bonds, and the output atoms."""

    cleaned_struc: Structure
    polymer_ligand_bonds: AtomLayout | None
    ligand_ligand_bonds: AtomLayout | None
    flat_output_layout: AtomLayout
    empty_output_struc: Structure
    chem_comp: dict[str, chem.ChemCompEntry]
    #: (chain id, residue id, atom name) of atoms that keep their slot and token in
    #: ``flat_output_layout`` but are masked: the leaving atoms of a family that masks
    #: them (``glycan_leaving="mask"``). ``empty_output_struc`` already lacks them.
    masked_atoms: frozenset[tuple[str, int, str]] = frozenset()


# the input structure ---------------------------------------------------------------
def _chain_residues(
    chain: ProteinChain | RnaChain | DnaChain | Ligand,
) -> tuple[list[str], str, bool]:
    """(residue names, chain type, from SMILES) of one query chain."""
    if isinstance(chain, ProteinChain):
        return chain.ccd_sequence(), PROTEIN_CHAIN, False
    if isinstance(chain, RnaChain):
        return chain.ccd_sequence(), RNA_CHAIN, False
    if isinstance(chain, DnaChain):
        return chain.ccd_sequence(), DNA_CHAIN, False
    if chain.ccd_ids is not None:
        codes = list(chain.ccd_ids)
        return codes, NON_POLYMER_CHAIN if len(codes) == 1 else BRANCHED_CHAIN, False
    if chain.smiles is not None:
        return [f"LIG_{chain.id}"], NON_POLYMER_CHAIN, True
    message = "Ligand must have one of CCD ID or SMILES set."
    raise ValueError(message)


def input_structure(query: FoldInput, ccd: chem.ChemComps) -> Structure:
    """One atom per residue (the first non-leaving CCD atom), or the bonded atoms."""
    chain_index = {c.id: i for i, c in enumerate(query.chains)}
    bonds = [
        ((chain_index[a[0]], a[1] - 1, a[2]), (chain_index[b[0]], b[1] - 1, b[2]))
        for a, b in (query.bonded_atom_pairs or ())
    ]
    by_residue: dict[tuple[int, int], dict[str, tuple[list[int], list[int]]]] = {}
    for i, (a, b) in enumerate(bonds):
        by_residue.setdefault(a[:2], {}).setdefault(a[2], ([], []))[0].append(i)
        by_residue.setdefault(b[:2], {}).setdefault(b[2], ([], []))[1].append(i)
    from_key = np.full(len(bonds), -1, dtype=np.int64)
    dest_key = np.full(len(bonds), -1, dtype=np.int64)
    chem_comp: dict[str, chem.ChemCompEntry] = {}
    chain_ids, chain_types, res_names, res_counts, atom_counts = [], [], [], [], []
    atom_names, atom_elements = [], []
    key = 0
    for c, chain in enumerate(query.chains):
        names, kind, from_smiles = _chain_residues(chain)
        for r, res_name in enumerate(names):
            if named := by_residue.get((c, r)):
                for atom, (froms, dests) in named.items():
                    atom_names.append(atom)
                    atom_elements.append(chem.type_symbol(ccd, res_name, atom))
                    from_key[froms] = key
                    dest_key[dests] = key
                    key += 1
                atom_counts.append(len(named))
            else:
                if from_smiles:
                    atom, element = "", "?"
                else:
                    atom = chem.first_non_leaving_atom(ccd, res_name)
                    element = chem.type_symbol(ccd, res_name, atom)
                atom_names.append(atom)
                atom_elements.append(element)
                key += 1
                atom_counts.append(1)
            if from_smiles:
                if ccd.get(res_name) is not None:
                    message = (
                        f"Ligand name {res_name} is in CCD: ligands made from SMILES"
                        " cannot take the name of a CCD component."
                    )
                    raise ValueError(message)
                entry = chem.ChemCompEntry(type="non-polymer", pdbx_smiles=chain.smiles)  # pyright: ignore[reportAttributeAccessIssue]
                if chem_comp.setdefault(res_name, entry) != entry:
                    message = (
                        f"Mismatching data for ligand {res_name}:"
                        f" {entry} != {chem_comp[res_name]}"
                    )
                    raise ValueError(message)
            res_names.append(res_name)
        chain_ids.append(int_id_to_str_id(c + 1))
        chain_types.append(kind)
        res_counts.append(len(names))
    chem_comp = chem.populate(ccd, chem_comp, set(res_names))
    n_chains = len(chain_ids)
    res_ids = (
        np.concatenate([np.arange(1, n + 1) for n in res_counts]).astype(np.int32)
        if res_names
        else np.empty(0, np.int32)
    )
    res_chain = np.repeat(np.arange(n_chains, dtype=np.int64), res_counts)
    zeros = np.zeros(key, dtype=np.float32)
    ids = [
        chain.id for chain in query.chains
    ]  # the query's own chain ids replace A, B, ...
    return Structure(
        name=query.sanitised_name(),
        chain_id=_objects(ids),
        chain_type=_objects(chain_types),
        chain_auth_asym_id=_objects(ids),
        chain_entity_id=_objects([str(i + 1) for i in range(n_chains)]),
        chain_entity_desc=_objects(["."] * n_chains),
        res_chain=res_chain,
        res_id=res_ids,
        res_name=_objects(res_names),
        res_auth_seq_id=res_ids.astype(str).astype(object),
        res_insertion_code=_objects(["?"] * len(res_names)),
        atom_key=np.arange(key, dtype=np.int64),
        atom_res=np.repeat(np.arange(len(res_names), dtype=np.int64), atom_counts),
        atom_name=_objects(atom_names),
        atom_element=_objects(atom_elements),
        atom_x=zeros,
        atom_y=zeros.copy(),
        atom_z=zeros.copy(),
        atom_b_factor=zeros.copy(),
        atom_occupancy=np.ones(key, dtype=np.float32),
        bond_from=from_key,
        bond_dest=dest_key,
        bond_type=np.full(len(bonds), COVALENT_BOND, dtype=object),
        bond_role=np.full(len(bonds), "?", dtype=object),
        chem_comp=chem_comp,
    )


# cleaning ---------------------------------------------------------------------------
def _unknown_chains(struc: Structure) -> np.ndarray:
    """Chains whose atoms all belong to one unknown residue type (UNK, N, DN, UNL)."""
    names = struc.atom_res_name
    chain = struc.atom_chain
    unknown = np.zeros(len(struc.chain_id), dtype=bool)
    for c in range(len(struc.chain_id)):
        atoms = names[chain == c]
        if len(atoms) and atoms[0] in UNKNOWN_TYPES and np.all(atoms == atoms[0]):
            unknown[c] = True
    return unknown


def _bond_atoms(
    struc: Structure,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    a, b = struc.bond_atom_indices()
    columns = {
        "chain_id": struc.atom_chain_id,
        "chain_type": struc.atom_chain_type,
        "res_id": struc.atom_res_id,
        "res_name": struc.atom_res_name,
        "atom_name": struc.atom_name,
    }
    coords = np.stack([struc.atom_x, struc.atom_y, struc.atom_z], axis=-1)
    return (
        {**{k: v[a] for k, v in columns.items()}, "coords": coords[a]},
        {**{k: v[b] for k, v in columns.items()}, "coords": coords[b]},
    )


def atom_layout_of(struc: Structure) -> AtomLayout:
    """Every atom of a structure as a flat layout."""
    return AtomLayout(
        atom_name=np.array(struc.atom_name, dtype=object),
        atom_element=np.array(struc.atom_element, dtype=object),
        res_name=np.array(struc.atom_res_name, dtype=object),
        res_id=np.array(struc.atom_res_id, dtype=int),
        chain_id=np.array(struc.atom_chain_id, dtype=object),
        chain_type=np.array(struc.atom_chain_type, dtype=object),
    )


def bond_layout(
    struc: Structure,
    *,
    types_1: Collection[str],
    types_2: Collection[str],
    threshold: float,
    res_names: Collection[str] | None,
    multiple_per_atom: bool,
) -> AtomLayout:
    """Covalent bonds between ``types_1`` and ``types_2`` chains, an ``(n, 2)`` layout.

    Kept: bonds shorter than ``threshold`` that join two residues with a ligand among
    them, or two chains without one; with ``res_names``, one side must be one of them.
    Without ``multiple_per_atom`` an atom takes part in its first bond only.
    """
    if not len(struc.bond_from):
        return empty_bonds()
    a, b = _bond_atoms(struc)
    types_1, types_2 = list(types_1), list(types_2)
    mask = (np.isin(a["chain_type"], types_1) & np.isin(b["chain_type"], types_2)) | (
        np.isin(a["chain_type"], types_2) & np.isin(b["chain_type"], types_1)
    )
    if res_names:
        names = list(res_names)
        mask &= np.isin(a["res_name"], names) | np.isin(b["res_name"], names)
    mask &= np.isin(struc.bond_type, [COVALENT_BOND])
    mask &= np.square(a["coords"] - b["coords"]).sum(axis=1) < threshold * threshold
    ligands = list(LIGAND_CHAIN_TYPES)
    is_ligand = np.isin(a["chain_type"], ligands) | np.isin(b["chain_type"], ligands)
    other_chain = a["chain_id"] != b["chain_id"]
    other_res = (a["res_id"] != b["res_id"]) | other_chain
    mask &= (other_chain & ~is_ligand) | (other_res & is_ligand)
    layout = AtomLayout(
        atom_name=np.stack(
            [a["atom_name"][mask], b["atom_name"][mask]], axis=1, dtype=object
        ),
        res_id=np.stack([a["res_id"][mask], b["res_id"][mask]], axis=1, dtype=int),
        chain_id=np.stack(
            [a["chain_id"][mask], b["chain_id"][mask]], axis=1, dtype=object
        ),
    )
    if not multiple_per_atom:
        seen: set = set()
        keep = []
        for chain_id, res_id, atom_name in zip(
            layout.chain_id, layout.res_id, layout.atom_name, strict=True
        ):
            first = (chain_id[0], res_id[0], atom_name[0])
            second = (chain_id[1], res_id[1], atom_name[1])
            keep.append(first not in seen and second not in seen)
            seen.update((first, second))
        layout = layout[np.array(keep, dtype=bool)]
    return fill_in_optional_fields(layout, reference_atoms=atom_layout_of(struc))


def bonded_atoms(
    polymer_ligand: AtomLayout | None,
    ligand_ligand: AtomLayout | None,
    res_id: int,
    chain_id: str,
) -> set[str]:
    """Names of the atoms of one residue that take part in an inter-residue bond."""
    names: set[str] = set()
    for bonds in (polymer_ligand, ligand_ligand):
        if bonds is None:
            continue
        rows = ((bonds.res_id == res_id) & (bonds.chain_id == chain_id)).any(axis=1)
        for atom_names, res_ids, chain_ids in zip(
            bonds.atom_name[rows], bonds.res_id[rows], bonds.chain_id[rows], strict=True
        ):
            if (res_ids[0], chain_ids[0]) == (res_id, chain_id):
                names.add(atom_names[0])
            elif (res_ids[1], chain_ids[1]) == (res_id, chain_id):
                names.add(atom_names[1])
    return names


def link_drop_atoms(
    res_name: str,
    chain_type: str,
    *,
    is_start_terminus: bool,
    is_end_terminus: bool,
    bonded: set[str],
    glycans: Collection[str],
) -> set[str]:
    """Atoms a residue loses when linked: peptide / phosphodiester, glycan O1."""
    drop: set[str] = set()
    if chain_type == PROTEIN_CHAIN:
        if not is_start_terminus:
            drop.update({"H", "H2", "H3"} if res_name == "PRO" else {"H2", "H3"})
        if not is_end_terminus:
            drop.update({"OXT", "HXT"})
    elif chain_type in NUCLEIC_ACID_CHAIN_TYPES:
        if not is_start_terminus:
            drop.add("OP3")
    elif (
        chain_type in LIGAND_CHAIN_TYPES and res_name in glycans and "O1" not in bonded
    ):
        drop.add("O1")
    return drop


def clean(struc: Structure, ccd: chem.ChemComps) -> Structure:
    """Drop unknown-only chains, non-CCD atoms, H, waters, glycan O1, polymer bonds.

    Chains come out in mmCIF order (A, ..., Z, AA, BA, ...); covalent bonds stay.
    """
    struc = struc.filter_atoms(~_unknown_chains(struc)[struc.atom_chain])

    def standard(i: int) -> bool:
        res = struc.atom_res_name[i]
        return (
            not ccd.get(res)
            or struc.atom_name[i] in chem.atom_names(ccd, res)
            or res == "UNL"
        )

    struc = struc.filter_atoms(
        np.array([standard(i) for i in range(struc.num_atoms)], dtype=bool)
    )
    order = sorted(
        range(len(struc.chain_id)), key=lambda c: str_id_to_int_id(struc.chain_id[c])
    )
    if order != list(range(len(order))):
        struc = struc.reorder_chains(order)
    struc = struc.filter_atoms(
        (struc.atom_element != "H") & (struc.atom_element != "D")
    )
    struc = struc.filter_atoms(struc.atom_chain_type != WATER)
    glycans = ccd.glycans
    polymer_ligand = bond_layout(
        struc,
        types_1=POLYMER_CHAIN_TYPES,
        types_2=LIGAND_CHAIN_TYPES,
        threshold=GLYCAN_BOND_THRESHOLD,
        res_names=glycans,
        multiple_per_atom=False,
    )
    ligand_ligand = bond_layout(
        struc,
        types_1=LIGAND_CHAIN_TYPES,
        types_2=LIGAND_CHAIN_TYPES,
        threshold=GLYCAN_BOND_THRESHOLD,
        res_names=glycans,
        multiple_per_atom=False,
    )
    glycan_atom = np.isin(struc.atom_res_name, list(glycans))
    if (
        not (ligand_ligand.atom_name == "O1").any()
        and not (polymer_ligand.atom_name == "O1").any()
    ):
        drop = (struc.atom_name == "O1") & glycan_atom
    else:
        drop = np.zeros(struc.num_atoms, dtype=bool)
        residues = sorted(set(struc.atom_res[glycan_atom].tolist()))
        for r in residues:
            res_name = struc.res_name[r]
            chain_id = struc.chain_id[struc.res_chain[r]]
            res_id = int(struc.res_id[r])
            names = link_drop_atoms(
                res_name,
                struc.chain_type[struc.res_chain[r]],
                is_start_terminus=False,
                is_end_terminus=False,
                bonded=bonded_atoms(polymer_ligand, ligand_ligand, res_id, chain_id),
                glycans=glycans,
            )
            for name in names:
                drop |= (
                    (struc.atom_name == name)
                    & (struc.atom_chain_id == chain_id)
                    & (struc.atom_res_id == res_id)
                )
    struc = struc.filter_atoms(~drop)
    if len(struc.bond_from):
        struc = struc.keep_bonds(np.isin(struc.bond_type, [COVALENT_BOND]))
    if len(struc.bond_from):
        a, b = struc.bond_atom_indices()
        types = struc.atom_chain_type
        polymer = np.isin(types[a], list(POLYMER_CHAIN_TYPES)) & np.isin(
            types[b], list(POLYMER_CHAIN_TYPES)
        )
        coords = np.stack([struc.atom_x, struc.atom_y, struc.atom_z], axis=-1).astype(
            np.float64
        )
        too_long = np.square(coords[a] - coords[b]).sum(axis=1) > 2.4 * 2.4
        struc = struc.keep_bonds(~polymer & ~too_long)
    return struc


def masked_leaving_atoms(
    flat: AtomLayout,
    ccd: chem.ChemComps,
    polymer_ligand: AtomLayout | None,
    ligand_ligand: AtomLayout | None,
) -> frozenset[tuple[str, int, str]]:
    """Return the leaving oxygen of each declared bond's glycan atom (chai-lab's rule).

    Per bond, the glycan side (the second atom first, then the first) loses the one
    oxygen bonded to it in its component that has no other heavy-atom bond in the
    residue; none when there are several. C1 loses O1, never the ring O5. At most
    one atom per bond, and an oxygen already masked is not counted again. Only
    glycan components of ligand chains (``ccd.glycans``) lose atoms.
    """
    present = set(
        zip(
            flat.chain_id.tolist(),
            flat.res_id.tolist(),
            flat.atom_name.tolist(),
            strict=True,
        )
    )
    masked: set[tuple[str, int, str]] = set()

    def leaving(chain: str, res_id: int, res_name: str, atom: str) -> list[str]:
        component = chem.all_atoms(ccd, res_name)
        heavy = {
            n
            for n, e in zip(
                component[chem.ATOM_ID], component[chem.TYPE_SYMBOL], strict=True
            )
            if e not in ("H", "D")
            and (chain, res_id, n) in present
            and (chain, res_id, n) not in masked
        }
        partners: dict[str, set[str]] = {n: set() for n in heavy}
        bonds = zip(component[chem.BOND_1], component[chem.BOND_2], strict=True)
        for one, two in bonds:
            if one in heavy and two in heavy:
                partners[one].add(two)
                partners[two].add(one)
        elements = dict(
            zip(component[chem.ATOM_ID], component[chem.TYPE_SYMBOL], strict=True)
        )
        return [
            n
            for n in sorted(partners.get(atom, ()))
            if elements[n] == "O" and len(partners[n]) == 1
        ]

    for bonds in (ligand_ligand, polymer_ligand):
        if bonds is None or bonds.res_name is None or bonds.chain_type is None:
            continue
        for row in range(bonds.shape[0]):
            for side in (1, 0):
                chain = str(bonds.chain_id[row, side])
                res_id = int(bonds.res_id[row, side])
                res_name = str(bonds.res_name[row, side])
                if (
                    bonds.chain_type[row, side] not in LIGAND_CHAIN_TYPES
                    or res_name not in ccd.glycans
                ):
                    continue
                atom = str(bonds.atom_name[row, side])
                found = leaving(chain, res_id, res_name, atom)
                if len(found) == 1:
                    masked.add((chain, res_id, found[0]))
                    break
    return frozenset(masked)


# the output atoms ---------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Residues:
    """Every residue of the cleaned structure with its chain and terminus flags."""

    res_name: np.ndarray
    res_id: np.ndarray
    chain_id: np.ndarray
    chain_type: np.ndarray
    is_start_terminus: np.ndarray
    is_end_terminus: np.ndarray
    smiles_string: np.ndarray


def residues_of(struc: Structure) -> Residues:
    """All residues (unresolved too); polymer termini from position and OXT atoms."""
    res_chain = struc.res_chain
    chain_id = struc.chain_id[res_chain]
    chain_type = struc.chain_type[res_chain]
    res_id = struc.res_id.astype(int)
    start = np.zeros(len(res_id), dtype=bool)
    for c in range(len(struc.chain_id)):
        rows = np.flatnonzero(res_chain == c)
        first = min(int(res_id[rows].min()), 1)
        start[rows] = res_id[rows] == first
    polymer = np.isin(chain_type, list(POLYMER_CHAIN_TYPES))
    start &= polymer
    row = {
        (c, int(r)): i for i, (c, r) in enumerate(zip(chain_id, res_id, strict=True))
    }
    atom_chain_id, atom_res_id = struc.atom_chain_id, struc.atom_res_id
    n_terminal = (struc.atom_chain_type == PROTEIN_CHAIN) & (
        (struc.atom_name == "H2")
        | ((struc.atom_name == "H") & (struc.atom_res_name == "PRO"))
    )
    for i in np.flatnonzero(n_terminal):
        start[row[(atom_chain_id[i], int(atom_res_id[i]))]] = True
    end = np.zeros(len(res_id), dtype=bool)
    for i in np.flatnonzero(struc.atom_name == "OXT"):
        end[row[(atom_chain_id[i], int(atom_res_id[i]))]] = True
    for i in range(len(res_id) - 1):
        if polymer[i] and chain_id[i] != chain_id[i + 1]:
            end[i] = True
    if len(res_id) and polymer[-1]:
        end[-1] = True
    if np.sum((struc.atom_element == "H") & (struc.atom_chain_type == PROTEIN_CHAIN)):
        message = (
            "Protonation states are not supported: the structure must have no"
            " protein hydrogens."
        )
        raise ValueError(message)
    smiles = [
        (struc.chem_comp[name].pdbx_smiles if struc.chem_comp.get(name) else None)
        for name in struc.res_name
    ]
    return Residues(
        res_name=np.array(struc.res_name, dtype=object),
        res_id=np.array(res_id, dtype=int),
        chain_id=np.array(chain_id, dtype=object),
        chain_type=np.array(chain_type, dtype=object),
        is_start_terminus=start,
        is_end_terminus=end,
        smiles_string=np.array(smiles, dtype=object),
    )


def smiles_atoms(smiles: str, res_name: str) -> list[tuple[str, str]]:
    """Return (name, element) of each heavy atom: element plus a count (C1, C2, O1)."""
    from rdkit import Chem  # noqa: PLC0415 - RDKit loads with the first SMILES ligand

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        message = (
            f"RDKit cannot read the SMILES of {res_name}: {smiles!r}. A userCCD"
            " entry defines a molecule without SMILES."
        )
        raise ValueError(message)
    counts: dict[str, int] = {}
    atoms = []
    for atom in mol.GetAtoms():
        element = atom.GetSymbol()
        counts[element] = counts.get(element, 0) + 1
        atoms.append((f"{element.upper()}{counts[element]}", element))
    return atoms


def flat_atom_layout(
    residues: Residues,
    ccd: chem.ChemComps,
    polymer_ligand: AtomLayout | None,
    ligand_ligand: AtomLayout | None,
    *,
    drop_glycan_o1: bool = True,
) -> AtomLayout:
    """Return every heavy atom of every residue, linking atoms dropped, in CCD order.

    Without ``drop_glycan_o1`` a glycan keeps its O1 (only the polymer links lose
    their leaving atoms).
    """
    names, elements, res_names, res_ids, chain_ids, chain_types = [], [], [], [], [], []
    for i in range(len(residues.res_name)):
        res_name = residues.res_name[i]
        if ccd.get(res_name):
            entry = chem.all_atoms(ccd, res_name)
            atoms = list(zip(entry[chem.ATOM_ID], entry[chem.TYPE_SYMBOL], strict=True))
        elif residues.smiles_string[i]:
            atoms = smiles_atoms(residues.smiles_string[i], res_name)
        else:
            message = f"{res_name} not found in CCD and no SMILES string"
            raise ValueError(message)
        atoms = [(n, e) for n, e in atoms if e not in ("H", "D")]
        drop = link_drop_atoms(
            res_name,
            residues.chain_type[i],
            is_start_terminus=bool(residues.is_start_terminus[i]),
            is_end_terminus=bool(residues.is_end_terminus[i]),
            bonded=bonded_atoms(
                polymer_ligand, ligand_ligand, residues.res_id[i], residues.chain_id[i]
            ),
            glycans=ccd.glycans if drop_glycan_o1 else (),
        )
        atoms = [(n, e) for n, e in atoms if n not in drop]
        names.extend(n for n, _ in atoms)
        elements.extend(e for _, e in atoms)
        res_names.extend([res_name] * len(atoms))
        res_ids.extend([residues.res_id[i]] * len(atoms))
        chain_ids.extend([residues.chain_id[i]] * len(atoms))
        chain_types.extend([residues.chain_type[i]] * len(atoms))
    return AtomLayout(
        atom_name=np.array(names, dtype=object),
        atom_element=np.array(elements, dtype=object),
        res_name=np.array(res_names, dtype=object),
        res_id=np.array(res_ids, dtype=int),
        chain_id=np.array(chain_ids, dtype=object),
        chain_type=np.array(chain_types, dtype=object),
    )


def output_structure(
    struc: Structure,
    ccd: chem.ChemComps,
    polymer_ligand: AtomLayout | None,
    ligand_ligand: AtomLayout | None,
    *,
    drop_glycan_o1: bool = True,
) -> tuple[Structure, AtomLayout]:
    """Return the empty (zero-coordinate) output structure and its flat layout."""
    pairs = []
    for bonds in (polymer_ligand, ligand_ligand):
        if bonds is not None:
            for chain_ids, res_ids, atom_names in zip(
                bonds.chain_id, bonds.res_id, bonds.atom_name, strict=True
            ):
                pairs.append(
                    (
                        (chain_ids[0], res_ids[0], atom_names[0]),
                        (chain_ids[1], res_ids[1], atom_names[1]),
                    )
                )
    residues = residues_of(struc)
    flat = flat_atom_layout(
        residues, ccd, polymer_ligand, ligand_ligand, drop_glycan_o1=drop_glycan_o1
    )
    all_residues: dict[str, list[tuple[str, int]]] = {}
    for chain_id, res_id, res_name in zip(
        residues.chain_id, residues.res_id, residues.res_name, strict=True
    ):
        all_residues.setdefault(chain_id, []).append((res_name, res_id))
    output = from_atoms(
        name=struc.name,
        chain_id=flat.chain_id,
        chain_type=flat.chain_type,  # pyright: ignore[reportArgumentType]
        res_id=flat.res_id.astype(np.int32),
        res_name=flat.res_name,  # pyright: ignore[reportArgumentType]
        atom_name=flat.atom_name,
        atom_element=flat.atom_element,  # pyright: ignore[reportArgumentType]
        all_residues=all_residues,
    )
    if pairs:
        output = output.add_bonds(pairs, COVALENT_BOND)
    return output, flat


def assemble(
    query: FoldInput, ccd: chem.ChemComps, *, glycan_leaving: str = "drop"
) -> Assembly:
    """Return the cleaned structure, its bonds and the output atoms.

    ``glycan_leaving`` is the family's rule for a glycan's leaving hydroxyl
    (``DenseSpec.glycan_leaving_atoms``): "drop" removes every glycan O1 (AF3);
    "mask" removes none and records the leaving oxygens of the declared bonds as
    :attr:`Assembly.masked_atoms` (:func:`masked_leaving_atoms`).
    """
    if glycan_leaving not in {"drop", "mask"}:
        message = f"glycan_leaving must be 'drop' or 'mask', not {glycan_leaving!r}"
        raise ValueError(message)
    cleaned = clean(input_structure(query, ccd), ccd)
    if not len(cleaned.chain_id):
        message = f"{query.name}: No chains in structure!"
        raise ValueError(message)
    every = bond_layout(
        cleaned,
        types_1=POLYMER_CHAIN_TYPES | LIGAND_CHAIN_TYPES,
        types_2=LIGAND_CHAIN_TYPES,
        threshold=BOND_THRESHOLD,
        res_names=None,
        multiple_per_atom=True,
    )
    is_ligand = np.isin(every.chain_type, list(LIGAND_CHAIN_TYPES))
    is_polymer = np.isin(every.chain_type, list(POLYMER_CHAIN_TYPES))
    ligand_ligand: AtomLayout | None = every[is_ligand.all(axis=1)]
    polymer_ligand: AtomLayout | None = every[
        is_ligand.any(axis=1) & is_polymer.any(axis=1)
    ]
    if not ligand_ligand.atom_name.size:  # pyright: ignore[reportOptionalMemberAccess]
        ligand_ligand = None
    if not polymer_ligand.atom_name.size:  # pyright: ignore[reportOptionalMemberAccess]
        polymer_ligand = None
    mask = glycan_leaving == "mask"
    output, flat = output_structure(
        cleaned, ccd, polymer_ligand, ligand_ligand, drop_glycan_o1=not mask
    )
    masked = (
        masked_leaving_atoms(flat, ccd, polymer_ligand, ligand_ligand)
        if mask
        else frozenset()
    )
    if masked:
        output = output.filter_atoms(
            np.array(
                [
                    (str(c), int(r), str(n)) not in masked
                    for c, r, n in zip(
                        output.atom_chain_id,
                        output.atom_res_id,
                        output.atom_name,
                        strict=True,
                    )
                ],
                dtype=bool,
            )
        )
    chem_comp = chem.populate(ccd, cleaned.chem_comp, smiles=True)
    output = dataclasses.replace(output, chem_comp=chem_comp)
    return Assembly(
        cleaned_struc=cleaned,
        polymer_ligand_bonds=polymer_ligand,
        ligand_ligand_bonds=ligand_ligand,
        flat_output_layout=flat,
        empty_output_struc=output,
        chem_comp=chem_comp,
        masked_atoms=masked,
    )


__all__ = [
    "Assembly",
    "AtomLayout",
    "Residues",
    "assemble",
    "bond_layout",
    "clean",
    "compute_gather_idxs",
    "flat_atom_layout",
    "input_structure",
    "output_structure",
    "residues_of",
]
