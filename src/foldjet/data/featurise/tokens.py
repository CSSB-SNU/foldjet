"""Tokens and the features that follow from them alone.

One token per standard polymer residue (represented by CA / C1'); one token per atom
for ligands and, flattened, for non-standard polymer residues. A token's atoms sit in
CCD order in a fixed number of slots, with empty slots where a residue lacks an atom
(e.g. a non-terminal OXT).
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np

from foldjet.data.constants import residue_names
from foldjet.data.featurise import ccd as chem
from foldjet.data.featurise.layout import (
    AtomLayout,
    GatherInfo,
    compute_gather_idxs,
    convert,
)
from foldjet.data.featurise.structure import (
    DNA_CHAIN,
    DNA_RNA_HYBRID_CHAIN,
    LIGAND_CHAIN_TYPES,
    NON_POLYMER_CHAIN_TYPES,
    NUCLEIC_ACID_CHAIN_TYPES,
    OTHER_CHAIN,
    PEPTIDE_CHAIN_TYPES,
    POLYMER_CHAIN_TYPES,
    PROTEIN_CHAIN,
    RNA_CHAIN,
    WATER,
)

MAX_ATOMS_PER_TOKEN = 24
STANDARD_POLYMER_CHAIN_TYPES = frozenset({PROTEIN_CHAIN, DNA_CHAIN, RNA_CHAIN})
_NUCLEIC_WITH_UNKNOWNS = frozenset(
    (*residue_names.NUCLEIC_TYPES, residue_names.UNK_RNA, residue_names.UNK_DNA)
)
_PROTEIN_WITH_UNKNOWN = frozenset((*residue_names.PROTEIN_TYPES, residue_names.UNK))
_VOCABULARY = {
    name: i for i, name in enumerate(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
}


@dataclasses.dataclass(frozen=True)
class PaddingShapes:
    """Padded sizes of the feature arrays."""

    num_tokens: int
    msa_size: int
    num_chains: int
    num_templates: int
    num_atoms: int


def pad_to(
    arr: np.ndarray, shape: tuple[int | None, ...], **kwargs: object
) -> np.ndarray:
    """Return ``arr`` padded at the end of each axis to ``shape`` (None: keep it)."""
    if arr.ndim != len(shape):
        message = f"arr and shape have different number of axes. {arr.shape=}, {shape=}"
        raise ValueError(message)
    width = []
    for axis, size in enumerate(shape):
        if size is None:
            width.append((0, 0))
        elif size >= arr.shape[axis]:
            width.append((0, size - arr.shape[axis]))
        else:
            message = f"Can not pad to a smaller shape. {arr.shape=}, {shape=}"
            raise ValueError(message)
    return np.pad(arr, pad_width=width, **kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType]


@dataclasses.dataclass(frozen=True)
class Tokens:
    """The tokens of an input: representative atoms, atom slots, standard index."""

    all_tokens: AtomLayout
    all_token_atoms_layout: AtomLayout
    standard_token_idxs: np.ndarray


def tokenize(  # noqa: PLR0915 - one pass over residues, then token slots
    flat: AtomLayout,
    ccd: chem.ChemComps,
    max_atoms_per_token: int = MAX_ATOMS_PER_TOKEN,
    *,
    flatten_non_standard_residues: bool = True,
) -> Tokens:
    """Return the tokens of a flat output layout (see the module docstring)."""
    token_idxs: list[int] = []
    single_atom: list[bool] = []
    standard: list[int] = []
    current = 0
    rows = zip(
        flat.chain_type,
        flat.chain_id,
        flat.res_id,
        flat.res_name,
        flat.atom_name,
        range(flat.shape[0]),
        strict=True,
    )  # pyright: ignore[reportArgumentType]
    for (chain_type, _, _), group in itertools.groupby(rows, key=lambda row: row[:3]):
        _, _, _, res_names, atom_names, idxs = zip(*group, strict=True)
        nucleic = chain_type in NUCLEIC_ACID_CHAIN_TYPES or chain_type == OTHER_CHAIN
        if chain_type in PEPTIDE_CHAIN_TYPES or nucleic:
            if nucleic:
                is_standard = res_names[0] in _NUCLEIC_WITH_UNKNOWNS
                centre = "C1'"
            else:
                is_standard = (
                    res_names[0] in _PROTEIN_WITH_UNKNOWN or res_names[0] == "MSE"
                )
                centre = "CA"
            if flatten_non_standard_residues and not is_standard:
                token_idxs.extend(idxs)
                single_atom.extend([True] * len(idxs))
                standard.extend([current] * len(idxs))
            else:
                token_idxs.append(
                    idxs[atom_names.index(centre)] if centre in atom_names else idxs[0]
                )
                single_atom.append(False)
                standard.append(current)
            current += 1
        elif chain_type in NON_POLYMER_CHAIN_TYPES:
            token_idxs.extend(idxs)
            single_atom.extend([True] * len(idxs))
            standard.extend([current] * len(idxs))
            current += len(idxs)
        # other chain types carry no tokens
    all_tokens = flat[token_idxs]
    present = set(zip(flat.chain_id, flat.res_id, flat.atom_name, strict=True))
    names, elements, res_names_out, res_ids, chain_ids, chain_types = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for i, single in enumerate(single_atom):
        if not single:
            chain_id, res_id, res_name = (
                all_tokens.chain_id[i],
                all_tokens.res_id[i],
                all_tokens.res_name[i],
            )  # pyright: ignore[reportOptionalSubscript]
            entry = chem.all_atoms(ccd, res_name)
            atom_names, atom_elements = [], []
            for name, element in zip(
                entry[chem.ATOM_ID], entry[chem.TYPE_SYMBOL], strict=True
            ):
                there = (chain_id, res_id, name) in present
                if element in ("H", "D") and not there:
                    continue
                atom_names.append(name if there else "")
                atom_elements.append(element if there else "")
            atom_names = atom_names[:max_atoms_per_token]
            atom_elements = atom_elements[:max_atoms_per_token]
            pad = max_atoms_per_token - len(atom_names)
            atom_names += [""] * pad
            atom_elements += [""] * pad
        else:
            pad = [""] * (max_atoms_per_token - 1)
            atom_names = [all_tokens.atom_name[i], *pad]
            atom_elements = [all_tokens.atom_element[i], *pad]  # pyright: ignore[reportOptionalSubscript]
        names.append(atom_names)
        elements.append(atom_elements)
        res_names_out.append([all_tokens.res_name[i]] * max_atoms_per_token)  # pyright: ignore[reportOptionalSubscript]
        res_ids.append([all_tokens.res_id[i]] * max_atoms_per_token)
        chain_ids.append([all_tokens.chain_id[i]] * max_atoms_per_token)
        chain_types.append([all_tokens.chain_type[i]] * max_atoms_per_token)  # pyright: ignore[reportOptionalSubscript]
    shape = (len(single_atom), max_atoms_per_token)
    layout = AtomLayout(
        atom_name=np.array(names, dtype=object).reshape(shape),
        atom_element=np.array(elements, dtype=object).reshape(shape),
        res_name=np.array(res_names_out, dtype=object).reshape(shape),
        res_id=np.array(res_ids, dtype=int).reshape(shape),
        chain_id=np.array(chain_ids, dtype=object).reshape(shape),
        chain_type=np.array(chain_types, dtype=object).reshape(shape),
    )
    return Tokens(all_tokens, layout, np.array(standard, dtype=np.int32))


def standard_residue(res_name: str, chain_type: str) -> str:
    """Return the closest standard residue of a polymer residue (UNK / N if none)."""
    letter = residue_names.one_letter(res_name, default="X")
    if chain_type in PEPTIDE_CHAIN_TYPES or chain_type == OTHER_CHAIN:
        return residue_names.PROTEIN_COMMON_ONE_TO_THREE.get(letter, residue_names.UNK)
    if chain_type == RNA_CHAIN:
        return letter if letter in residue_names.RNA_TYPES else residue_names.UNK_RNA
    if chain_type == DNA_CHAIN:
        return residue_names.DNA_ONE_TO_CCD.get(letter, residue_names.UNK_RNA)
    if chain_type == DNA_RNA_HYBRID_CHAIN:
        return (
            res_name
            if res_name in (*residue_names.NUCLEIC_TYPES, residue_names.UNK_RNA)
            else residue_names.UNK_RNA
        )
    message = f"Expected a protein/DNA/RNA chain but got {chain_type}"
    raise ValueError(message)


def token_features(
    all_tokens: AtomLayout, padding: PaddingShapes
) -> dict[str, np.ndarray]:
    """Return residue / token indices, residue type, chain ids and token kinds."""
    n = padding.num_tokens
    chain_type = all_tokens.chain_type
    aatype = []
    for res_name, kind in zip(all_tokens.res_name, chain_type, strict=True):  # pyright: ignore[reportArgumentType]
        if kind in POLYMER_CHAIN_TYPES:
            name = standard_residue(res_name, kind)
            if kind == DNA_CHAIN and name == residue_names.UNK_DNA:
                name = residue_names.UNK_RNA
        elif kind in NON_POLYMER_CHAIN_TYPES:
            name = residue_names.UNK
        else:
            message = f"Chain type {kind} not polymer or ligand."
            raise ValueError(message)
        aatype.append(_VOCABULARY[name])
    asym, entity, sym = {}, {}, {}
    seen_sequences: dict[str, tuple[int, int]] = {}
    for chain_id in all_tokens.chain_id:
        if chain_id in asym:
            continue
        asym[chain_id] = len(asym) + 1
        sequence = ",".join(all_tokens.res_name[all_tokens.chain_id == chain_id])  # pyright: ignore[reportOptionalSubscript]
        if sequence in seen_sequences:
            entity_id, sym_id = seen_sequences[sequence]
            sym_id += 1
        else:
            entity_id, sym_id = len(seen_sequences) + 1, 1
        seen_sequences[sequence] = (entity_id, sym_id)
        entity[chain_id], sym[chain_id] = entity_id, sym_id
    standard_chains = list(NON_POLYMER_CHAIN_TYPES) + list(STANDARD_POLYMER_CHAIN_TYPES)
    columns = {
        "residue_index": all_tokens.res_id.astype(np.int32),
        "token_index": np.arange(1, len(all_tokens.atom_name) + 1).astype(np.int32),
        "aatype": np.array(aatype, dtype=np.int32),
        "seq_mask": np.ones(all_tokens.shape[0], dtype=bool),
        "entity_id": np.array([entity[c] for c in all_tokens.chain_id], dtype=np.int32),
        "asym_id": np.array([asym[c] for c in all_tokens.chain_id], dtype=np.int32),
        "sym_id": np.array([sym[c] for c in all_tokens.chain_id], dtype=np.int32),
    }
    kinds = {
        "is_protein": chain_type == PROTEIN_CHAIN,
        "is_rna": chain_type == RNA_CHAIN,
        "is_dna": chain_type == DNA_CHAIN,
        "is_ligand": np.isin(chain_type, list(LIGAND_CHAIN_TYPES)),  # pyright: ignore[reportArgumentType]
        "is_nonstandard_polymer_chain": np.isin(
            chain_type, standard_chains, invert=True
        ),  # pyright: ignore[reportArgumentType]
        "is_water": chain_type == WATER,
    }
    out = {k: pad_to(v, (n,)) for k, v in columns.items()}
    out["seq_length"] = np.array(all_tokens.shape[0], dtype=np.int32)
    out.update({k: pad_to(np.asarray(v), (n,)) for k, v in kinds.items()})
    return out


def predicted_structure_info(
    tokens: Tokens, padding: PaddingShapes
) -> dict[str, np.ndarray]:
    """Return which token slots hold an atom, and each token's representative slot."""
    layout = tokens.all_token_atoms_layout
    centre = np.zeros(padding.num_tokens, dtype=np.int32)
    for i in range(tokens.all_tokens.shape[0]):
        atoms = list(layout.atom_name[i, :])
        name = tokens.all_tokens.atom_name[i]
        centre[i] = atoms.index(name) if name in atoms else 0
    return {
        "pred_dense_atom_mask": pad_to(
            layout.atom_name.astype(bool), (padding.num_tokens, None)
        ),
        "residue_center_index": centre,
    }


def _bond_gather_layout(
    atom_name: np.ndarray,
    res_id: np.ndarray,
    chain_id: np.ndarray,
    chain_type: np.ndarray | None,
) -> AtomLayout:
    return AtomLayout(
        atom_name=atom_name, res_id=res_id, chain_id=chain_id, chain_type=chain_type
    )


def _empty_pairs() -> AtomLayout:
    shape = (0, 2)
    return _bond_gather_layout(
        np.array([], dtype=object).reshape(shape),
        np.array([], dtype=int).reshape(shape),
        np.array([], dtype=object).reshape(shape),
        None,
    )


def polymer_ligand_bond_info(
    tokens: Tokens, bonds: AtomLayout | None, padding: PaddingShapes
) -> dict[str, np.ndarray]:
    """Return token pairs of polymer-ligand bonds: the token that holds each atom.

    A standard residue is one token, named by its centre atom (CA / C1'), so a
    bond to any of its atoms lands on that token. A residue tokenised per atom
    (a modified residue such as SEP or PSU) has a token for every atom, and the
    bond lands on the bonded atom's own token, not on its CA.
    """
    n = padding.num_tokens
    if bonds is not None:
        names = bonds.atom_name.copy()
        token_atoms = set(
            zip(
                tokens.all_tokens.chain_id,
                tokens.all_tokens.res_id,
                tokens.all_tokens.atom_name,
                strict=True,
            )
        )
        own_token = np.array(
            [
                (c, r, a) in token_atoms
                for c, r, a in zip(
                    bonds.chain_id.ravel(),
                    bonds.res_id.ravel(),
                    bonds.atom_name.ravel(),
                    strict=True,
                )
            ],
            dtype=bool,
        ).reshape(names.shape)
        peptide = np.isin(bonds.chain_type, list(PEPTIDE_CHAIN_TYPES)) & ~own_token
        nucleic = (
            np.isin(bonds.chain_type, [*NUCLEIC_ACID_CHAIN_TYPES, OTHER_CHAIN])
            & ~own_token
        )
        names[peptide] = "CA"  # pyright: ignore[reportArgumentType]
        names[nucleic] = "C1'"  # pyright: ignore[reportArgumentType]
        adjusted = _bond_gather_layout(
            names, bonds.res_id, bonds.chain_id, bonds.chain_type
        )
        in_crop = np.all(
            compute_gather_idxs(
                source_layout=tokens.all_tokens, target_layout=adjusted
            ).gather_mask,
            axis=1,
        )
        adjusted = adjusted[in_crop.astype(bool), :]
    else:
        adjusted = _empty_pairs()
    to_tokens = compute_gather_idxs(
        source_layout=tokens.all_tokens, target_layout=adjusted.copy_and_pad_to((n, 2))
    )
    if bonds is not None:
        to_atoms = compute_gather_idxs(
            source_layout=tokens.all_token_atoms_layout,
            target_layout=bonds.copy_and_pad_to((n, 2)),
        )
    else:
        to_atoms = GatherInfo(
            gather_idxs=np.zeros((n, 2), dtype=int),
            gather_mask=np.zeros((n, 2), dtype=bool),
            input_shape=np.array((n, tokens.all_token_atoms_layout.shape[1])),
        )
    return {
        **to_tokens.as_dict("tokens_to_polymer_ligand_bonds"),
        **to_atoms.as_dict("token_atoms_to_polymer_ligand_bonds"),
    }


def ligand_ligand_bond_layout(
    all_tokens: AtomLayout, bonds: AtomLayout | None
) -> AtomLayout:
    """Return the ligand-ligand bonds between token atoms, hydrogen bonds dropped."""
    if bonds is None:
        return _empty_pairs()
    present = set(
        zip(all_tokens.chain_id, all_tokens.res_id, all_tokens.atom_name, strict=True)
    )
    keep = [
        (c[0], r[0], a[0]) in present and (c[1], r[1], a[1]) in present
        for c, r, a in zip(bonds.chain_id, bonds.res_id, bonds.atom_name, strict=True)
    ]
    bonds = bonds[np.array(keep).astype(bool)]
    bonds = bonds[~np.char.startswith(bonds.atom_name.astype(str), "H").any(axis=1)]
    return _bond_gather_layout(
        bonds.atom_name, bonds.res_id, bonds.chain_id, bonds.chain_type
    )


def ligand_ligand_bond_info(
    all_tokens: AtomLayout, bonds: AtomLayout | None, padding: PaddingShapes
) -> dict[str, np.ndarray]:
    """Return token pairs of ligand-ligand bonds, padded to ten per token."""
    layout = ligand_ligand_bond_layout(all_tokens, bonds).copy_and_pad_to(
        (padding.num_tokens * 10, 2)
    )
    return compute_gather_idxs(source_layout=all_tokens, target_layout=layout).as_dict(
        "tokens_to_ligand_ligand_bonds"
    )


def pseudo_beta_info(
    layout: AtomLayout, ccd: chem.ChemComps, padding: PaddingShapes
) -> dict[str, np.ndarray]:
    """Return each token's pseudo-beta atom: CB (GLY: CA), purine C4, pyrimidine C2."""
    atom_idxs = []
    for t in range(layout.shape[0]):
        chain_type = layout.chain_type[t, 0]  # pyright: ignore[reportOptionalSubscript]
        names = list(layout.atom_name[t, :])
        index = None
        if chain_type == PROTEIN_CHAIN:
            if "CB" in names:
                index = names.index("CB")
            elif "CA" in names:
                index = names.index("CA")
        elif chain_type in NUCLEIC_ACID_CHAIN_TYPES or chain_type == OTHER_CHAIN:
            res_name = layout.res_name[t, 0]  # pyright: ignore[reportOptionalSubscript]
            component = ccd.get(res_name)
            if component:
                parent = component["_chem_comp.mon_nstd_parent_comp_id"][0]
                if parent != "?":
                    res_name = parent
            atom = "C4" if res_name in {"A", "G", "DA", "DG"} else "C2"
            if atom in names:
                index = names.index(atom)
        else:  # ligands (one atom per token) and chain types without a rule
            index = 0
        if index is None:
            (valid,) = np.nonzero(layout.atom_name[t, :])
            index = valid[0] if valid.shape[0] > 0 else 0
        atom_idxs.append(index)
    target = layout[list(range(layout.shape[0])), atom_idxs].copy_and_pad_to(
        (padding.num_tokens,)
    )
    return compute_gather_idxs(source_layout=layout, target_layout=target).as_dict(
        "token_atoms_to_pseudo_beta"
    )


def atom_cross_att(
    layout: AtomLayout,
    padding: PaddingShapes,
    queries_subset_size: int = 32,
    keys_subset_size: int = 128,
) -> dict[str, np.ndarray]:
    """Return gathers between token atoms, query blocks and their key windows."""
    token_atoms = layout.copy_and_pad_to((padding.num_tokens, layout.shape[1]))
    mask = token_atoms.atom_name.astype(bool)
    flat = token_atoms[mask]
    num_atoms = flat.shape[0]
    padded = flat.copy_and_pad_to((padding.num_atoms,))
    blocks = padding.num_atoms // queries_subset_size
    queries = AtomLayout.from_array(
        padded.to_array().reshape((6, blocks, queries_subset_size))
    )
    centres = np.arange(queries_subset_size / 2, padding.num_atoms, queries_subset_size)
    windows = (
        centres[:, None]
        + np.arange(-keys_subset_size / 2, keys_subset_size / 2)[None, :]
    ).astype(int)
    for row in range(windows.shape[0]):
        if windows[row, 0] < 0:
            windows[row, :] -= windows[row, 0]
        elif windows[row, -1] > num_atoms - 1:
            windows[row, :] -= windows[row, -1] - (num_atoms - 1)
    keys = padded[windows]
    token_atoms_to_queries = compute_gather_idxs(
        source_layout=token_atoms, target_layout=queries
    )
    token_atoms_to_keys = compute_gather_idxs(
        source_layout=token_atoms, target_layout=keys
    )
    queries_to_keys = compute_gather_idxs(source_layout=queries, target_layout=keys)
    queries_to_token_atoms = compute_gather_idxs(
        source_layout=queries, target_layout=token_atoms
    )
    token_idxs = np.broadcast_to(
        np.arange(padding.num_tokens).astype(np.int64)[:, None], token_atoms.shape
    )
    input_shape = np.array((padding.num_tokens,))
    tokens_to_queries = GatherInfo(
        gather_idxs=convert(token_atoms_to_queries, token_idxs, layout_axes=(0, 1)),
        gather_mask=convert(token_atoms_to_queries, mask, layout_axes=(0, 1)),
        input_shape=input_shape,
    )
    tokens_to_keys = GatherInfo(
        gather_idxs=convert(token_atoms_to_keys, token_idxs, layout_axes=(0, 1)),
        gather_mask=convert(token_atoms_to_keys, mask, layout_axes=(0, 1)),
        input_shape=input_shape,
    )
    return {
        **token_atoms_to_queries.as_dict("token_atoms_to_queries"),
        **tokens_to_queries.as_dict("tokens_to_queries"),
        **tokens_to_keys.as_dict("tokens_to_keys"),
        **queries_to_keys.as_dict("queries_to_keys"),
        **queries_to_token_atoms.as_dict("queries_to_token_atoms"),
    }
