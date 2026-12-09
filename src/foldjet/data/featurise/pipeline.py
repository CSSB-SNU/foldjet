"""Whole-input featurisation: one example dict per RNG seed.

The steps, in order: the input structure is built and cleaned, its inter-residue
bonds found and the output atoms laid out (`assembly`); the atoms are tokenised
(`tokens`); the token count is padded to its bucket; then the token, MSA,
template, reference-conformer, bond, pseudo-beta, cross-attention and frame
features are built. Two conformers are drawn per residue: one from the seed's
random stream, which the network reads, and one from a fixed seed, which only
decides the ligand frames, so the frames do not change with the seed.

An example is a flat dict of numpy arrays. The objects the output path needs
(the cleaned and the empty output structure, the token and output atom layouts
and the bond layouts) ride along as 0-d object arrays; `unwrap` returns them.
"""

from __future__ import annotations

import bisect
import dataclasses
import datetime
import itertools
import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from foldjet.data.featurise import assembly, msa, ref, templates, tokens
from foldjet.data.featurise.layout import unwrap, wrap

if TYPE_CHECKING:
    from collections.abc import Sequence

    from foldjet.data.featurise.ccd import ChemComps
    from foldjet.data.featurise.layout import AtomLayout
    from foldjet.data.featurise.query import FoldInput

_LOG = logging.getLogger(__name__)

AVERAGE_ATOMS_PER_TOKEN = 24
QUERIES_SUBSET_SIZE = 32
KEYS_SUBSET_SIZE = 128
MSA_CROP_SIZE = 16384
PAD_NUM_CHAINS = 1000
#: The seed of the conformers that only decide the ligand frames.
DETERMINISTIC_FRAMES_SEED = 12312837

#: Keys of the objects an example carries for the output path, in example order.
OBJECT_KEYS = (
    "cleaned_struc",
    "token_atoms_layout",
    "flat_output_layout",
    "empty_output_struc",
    "polymer_ligand_bonds",
    "ligand_ligand_bonds",
)


_GATHERS = (
    "tokens_to_polymer_ligand_bonds",
    "token_atoms_to_polymer_ligand_bonds",
    "tokens_to_ligand_ligand_bonds",
    "token_atoms_to_pseudo_beta",
    "token_atoms_to_queries",
    "tokens_to_queries",
    "tokens_to_keys",
    "queries_to_keys",
    "queries_to_token_atoms",
)
#: Every key of a featurised example, in order.
EXAMPLE_KEYS = (
    *("msa", "msa_mask", "deletion_matrix", "profile", "deletion_mean"),
    "num_alignments",
    *("template_aatype", "template_atom_positions", "template_atom_mask"),
    *("residue_index", "token_index", "aatype", "seq_mask", "entity_id"),
    *("asym_id", "sym_id", "seq_length", "is_protein", "is_rna", "is_dna"),
    *("is_ligand", "is_nonstandard_polymer_chain", "is_water"),
    *("ref_pos", "ref_mask", "ref_element", "ref_charge", "ref_atom_name_chars"),
    "ref_space_uid",
    *("pred_dense_atom_mask", "residue_center_index"),
    *(
        f"{name}:{field}"
        for name in _GATHERS
        for field in ("gather_idxs", "gather_mask", "input_shape")
    ),
    *OBJECT_KEYS,
    "frames_mask",
)


class NanDataError(ValueError):
    """A featurised array holds a NaN."""


def bucket_size(num_tokens: int, buckets: Sequence[int] | None) -> int:
    """Return the smallest bucket that holds ``num_tokens`` (itself past the last)."""
    if buckets is None:
        return num_tokens
    if not buckets:
        message = "Buckets must be non-empty."
        raise ValueError(message)
    if any(a >= b for a, b in itertools.pairwise(buckets)):
        message = f"Buckets must be in strictly increasing order. Got {buckets=}."
        raise ValueError(message)
    index = bisect.bisect_left(buckets, num_tokens)
    if index == len(buckets):
        _LOG.warning(
            "%d tokens exceed the largest bucket %d: padding to the token count.",
            num_tokens,
            buckets[-1],
        )
        return num_tokens
    return buckets[index]


def padding_shapes(
    num_tokens: int, buckets: Sequence[int] | None
) -> tokens.PaddingShapes:
    """Return the padded sizes for ``num_tokens`` tokens."""
    padded = bucket_size(num_tokens, buckets)
    atoms = padded * AVERAGE_ATOMS_PER_TOKEN
    atoms = int(np.ceil(atoms / QUERIES_SUBSET_SIZE) * QUERIES_SUBSET_SIZE)
    return tokens.PaddingShapes(
        num_tokens=padded,
        msa_size=MSA_CROP_SIZE,
        num_chains=PAD_NUM_CHAINS,
        num_templates=templates.MAX_TEMPLATES,
        num_atoms=atoms,
    )


def validate(query: FoldInput) -> None:
    """Raise if a protein or RNA chain has no MSA / templates set (not even empty)."""
    for i, chain in enumerate(query.of_kind("protein")):
        if chain.unpaired_msa is None:
            message = f"Protein chain {i + 1} is missing unpaired MSA."
            raise ValueError(message)
        if chain.paired_msa is None:
            message = f"Protein chain {i + 1} is missing paired MSA."
            raise ValueError(message)
        if chain.templates is None:
            message = f"Protein chain {i + 1} is missing Templates."
            raise ValueError(message)
    for i, chain in enumerate(query.of_kind("rna")):
        if chain.unpaired_msa is None:
            message = f"RNA chain {i + 1} is missing unpaired MSA."
            raise ValueError(message)


@dataclasses.dataclass(frozen=True)
class Featurised:
    """One seed's example, plus what a structural re-tokenisation is rebuilt from."""

    example: dict[str, np.ndarray]
    capture: dict[str, Any]


def featurise_seed(
    query: FoldInput,
    ccd: ChemComps,
    seed: int,
    *,
    buckets: Sequence[int] | None = None,
    max_modified: datetime.date | None = None,
    max_iterations: int | None = None,
    glycan_leaving: str = "drop",
) -> Featurised:
    """Featurise ``query`` for one RNG seed.

    ``glycan_leaving`` is the family's glycan leaving-atom rule
    (``DenseSpec.glycan_leaving_atoms``, :func:`assembly.assemble`).
    """
    asm = assembly.assemble(query, ccd, glycan_leaving=glycan_leaving)
    tok = tokens.tokenize(asm.flat_output_layout, ccd)
    layout = tok.all_token_atoms_layout
    padding = padding_shapes(tok.all_tokens.shape[0], buckets)
    cross_att = tokens.atom_cross_att(
        layout, padding, QUERIES_SUBSET_SIZE, KEYS_SUBSET_SIZE
    )
    cutoff = datetime.date.max if max_modified is None else max_modified

    example: dict[str, Any] = {}
    example.update(
        msa.msa_features(tok.all_tokens, tok.standard_token_idxs, padding, query)
    )
    example.update(
        templates.template_features(
            tok.all_tokens, tok.standard_token_idxs, padding, query
        )
    )
    example.update(tokens.token_features(tok.all_tokens, padding))
    features, ligand_bonds = ref.ref_structure(
        layout,
        ccd,
        asm.chem_comp,
        padding,
        np.random.RandomState(seed),
        max_modified=cutoff,
        max_iterations=max_iterations,
        ligand_bonds=asm.ligand_ligand_bonds,
    )
    fixed, _ = ref.ref_structure(
        layout,
        ccd,
        asm.chem_comp,
        padding,
        np.random.RandomState(DETERMINISTIC_FRAMES_SEED),
        max_modified=cutoff,
        max_iterations=None,
        ligand_bonds=ligand_bonds,
        embed_polymers=False,
    )
    example.update(features)
    example.update(tokens.predicted_structure_info(tok, padding))
    example.update(
        tokens.polymer_ligand_bond_info(tok, asm.polymer_ligand_bonds, padding)
    )
    example.update(
        tokens.ligand_ligand_bond_info(tok.all_tokens, ligand_bonds, padding)
    )
    example.update(tokens.pseudo_beta_info(layout, ccd, padding))
    example.update(cross_att)
    objects = (
        asm.cleaned_struc,
        layout.copy_and_pad_to((padding.num_tokens, layout.shape[1])),
        asm.flat_output_layout,
        asm.empty_output_struc,
        asm.polymer_ligand_bonds,
        asm.ligand_ligand_bonds,
    )
    example.update(
        {key: wrap(value) for key, value in zip(OBJECT_KEYS, objects, strict=True)}
    )
    example["frames_mask"] = ref.frames_mask(
        tok.all_tokens, layout, fixed["ref_pos"], fixed["ref_mask"], padding
    )
    if asm.masked_atoms:
        _mask_leaving_atoms(example, layout, asm)
    example = {key: example[key] for key in EXAMPLE_KEYS}
    for name, value in example.items():
        if value.dtype.kind in "biufc" and np.isnan(np.sum(value)):
            message = (
                f"The featurised input contains NaNs: {name}, input {query.name},"
                f" seed {seed}"
            )
            raise NanDataError(message)
    capture = {
        "all_tokens": tok.all_tokens,
        "all_token_atoms_layout": layout,
        "atom_cross_att": cross_att,
        "padding_shapes": padding,
        "ccd": ccd,
        "chemical_components_data": asm.chem_comp,
        "ref_max_modified_date": max_modified,
        "conformer_max_iterations": None,
    }
    return Featurised(example, capture)


def _mask_leaving_atoms(
    example: dict[str, Any], layout: AtomLayout, asm: assembly.Assembly
) -> None:
    """Mask ``asm.masked_atoms`` in place; their slots and tokens stay.

    chai-lab keeps a leaving atom the same way, with ``atom_exists_mask`` off.
    The atom keeps its reference features (``ref_mask`` stays on) but is not
    predicted, attended or pooled (``pred_dense_atom_mask`` off), and the output
    layout loses it (``empty_output_struc`` is built without it).
    """
    names = layout.atom_name
    mask = np.array(example["pred_dense_atom_mask"], copy=True)
    for token, slot in zip(*np.nonzero(names.astype(bool)), strict=True):
        atom = (
            str(layout.chain_id[token, slot]),
            int(layout.res_id[token, slot]),
            str(names[token, slot]),
        )
        if atom in asm.masked_atoms:
            mask[token, slot] = 0
    example["pred_dense_atom_mask"] = mask
    flat = asm.flat_output_layout
    keep = np.array(
        [
            (str(c), int(r), str(n)) not in asm.masked_atoms
            for c, r, n in zip(flat.chain_id, flat.res_id, flat.atom_name, strict=True)
        ],
        dtype=bool,
    )
    example["flat_output_layout"] = wrap(flat[keep])


def featurise(
    query: FoldInput,
    ccd: ChemComps,
    *,
    buckets: Sequence[int] | None = None,
    max_iterations: int | None = None,
    verbose: bool = False,
    glycan_leaving: str = "drop",
) -> list[Featurised]:
    """Featurise ``query`` once per RNG seed, in seed order."""
    validate(query)
    out = []
    for seed in query.rng_seeds:
        if verbose:
            print(f"Featurising {query.name} with rng_seed {seed}.")  # noqa: T201 - CLI progress
        out.append(
            featurise_seed(
                query,
                ccd,
                seed,
                buckets=buckets,
                max_iterations=max_iterations,
                glycan_leaving=glycan_leaving,
            )
        )
    return out


__all__ = [
    "EXAMPLE_KEYS",
    "OBJECT_KEYS",
    "Featurised",
    "NanDataError",
    "bucket_size",
    "featurise",
    "featurise_seed",
    "padding_shapes",
    "unwrap",
    "validate",
    "wrap",
]
