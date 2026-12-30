"""Typed views of the flat feature dictionary that the dense graph reads.

The featurised example is a flat ``{key: tensor}`` mapping. Each class below is
one named group of those keys; ``from_data_dict`` picks a group out of the
mapping and ``as_data_dict`` writes it back under the same keys, so a batch can
round-trip through plain dictionaries (padding, device moves, collation).

Every group declares its keys in ``_KEYS`` (field -> key), its optional keys in
``_OPTIONAL`` (absent from the mapping -> ``None``, and not written back) and its
gather tables in ``_GATHERS`` (field -> key prefix of an ``atom_layout.GatherInfo``).
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Self

import torch

from foldjet.data.features import bond_orders, chirality
from foldjet.runtime.utils import atom_layout

type BatchDict = dict[str, torch.Tensor]


class _Group:
    """Generic dictionary <-> dataclass conversion driven by the class tables."""

    _KEYS: ClassVar[dict[str, str]] = {}
    _OPTIONAL: ClassVar[dict[str, str]] = {}
    _GATHERS: ClassVar[dict[str, str]] = {}

    @classmethod
    def from_data_dict(cls, batch: BatchDict) -> Self:
        """Pick this group's entries out of a flat feature mapping."""
        values: dict[str, Any] = {f: batch[k] for f, k in cls._KEYS.items()}
        values.update({f: batch.get(k) for f, k in cls._OPTIONAL.items()})
        values.update(
            {
                f: atom_layout.GatherInfo.from_dict(batch, key_prefix=p)
                for f, p in cls._GATHERS.items()
            }
        )
        return cls(**values)

    def as_data_dict(self) -> BatchDict:
        """Write this group back under its feature keys."""
        out: BatchDict = {k: getattr(self, f) for f, k in self._KEYS.items()}
        for f, p in self._GATHERS.items():
            out.update(getattr(self, f).as_dict(key_prefix=p))
        for f, k in self._OPTIONAL.items():
            value = getattr(self, f)
            if value is not None:
                out[k] = value
        return out


@dataclasses.dataclass(frozen=True)
class MSA(_Group):
    """Alignment rows with their mask, deletions and per-column statistics."""

    rows: torch.Tensor
    mask: torch.Tensor
    deletion_matrix: torch.Tensor
    #: Per-column residue-type frequencies over the alignment rows.
    profile: torch.Tensor
    #: Per-column mean deletion count over the alignment rows.
    deletion_mean: torch.Tensor
    #: How many alignment rows the example carries.
    num_alignments: torch.Tensor

    _KEYS: ClassVar[dict[str, str]] = {
        "rows": "msa",
        "mask": "msa_mask",
        "deletion_matrix": "deletion_matrix",
        "profile": "profile",
        "deletion_mean": "deletion_mean",
        "num_alignments": "num_alignments",
    }

    def has_alignment(self) -> bool:
        """Whether any row other than the query carries information.

        A fold with no alignment still arrives with the query as its MSA,
        sometimes more than once; what matters is whether a valid row differs
        from the query or records a deletion.
        """
        valid = self.mask.bool().any(dim=-1)
        if not bool(valid.any()):
            return False
        rows = self.rows[valid]
        return bool((rows != self.rows[0]).any()) or bool(
            (self.deletion_matrix[valid] != 0).any()
        )

    def without_alignment(self) -> Self:
        """Return the same MSA with every row masked and the statistics zeroed.

        A family trained on an EMPTY MSA context when no alignment exists sees
        no query row, no profile and no deletion mean -- not a profile computed
        from the query alone, which is a one-hot of the sequence.
        """
        return dataclasses.replace(
            self,
            mask=torch.zeros_like(self.mask),
            profile=torch.zeros_like(self.profile),
            deletion_mean=torch.zeros_like(self.deletion_mean),
        )

    def index_msa_rows(self, indices: torch.Tensor) -> Self:
        """Keep the rows ``indices`` (1-D); the column statistics are unchanged."""
        if indices.ndim != 1:
            message = f"row indices must be 1-D, got shape {tuple(indices.shape)}"
            raise ValueError(message)
        return dataclasses.replace(
            self,
            rows=self.rows[indices],
            mask=self.mask[indices],
            deletion_matrix=self.deletion_matrix[indices],
        )


@dataclasses.dataclass(frozen=True)
class Templates(_Group):
    """Template slots [T, N]: residue types, dense positions (24 x 3), atom mask."""

    aatype: torch.Tensor
    atom_positions: torch.Tensor
    atom_mask: torch.Tensor

    _KEYS: ClassVar[dict[str, str]] = {
        "aatype": "template_aatype",
        "atom_positions": "template_atom_positions",
        "atom_mask": "template_atom_mask",
    }

    def __getitem__(self, index: int) -> Self:
        return type(self)(*(getattr(self, f)[index] for f in self._KEYS))


@dataclasses.dataclass(frozen=True)
class TokenFeatures(_Group):
    """Per-token identity, chain bookkeeping and molecule-type flags.

    ``asym_id`` numbers chains, ``entity_id`` numbers distinct sequences and
    ``sym_id`` numbers the copies of one entity (two copies of A and one of B:
    asym 1 2 3, entity 1 1 2, sym 1 2 1).
    """

    residue_index: torch.Tensor
    token_index: torch.Tensor
    aatype: torch.Tensor
    mask: torch.Tensor
    seq_length: torch.Tensor
    asym_id: torch.Tensor
    entity_id: torch.Tensor
    sym_id: torch.Tensor
    is_protein: torch.Tensor
    is_rna: torch.Tensor
    is_dna: torch.Tensor
    is_ligand: torch.Tensor
    is_nonstandard_polymer_chain: torch.Tensor
    is_water: torch.Tensor
    #: Per-token protein language-model embeddings, where the input carries
    #: them. A family that reads none stays byte-identical when this is absent.
    lm_embeddings: torch.Tensor | None = None

    _KEYS: ClassVar[dict[str, str]] = {
        **{
            f: f
            for f in (
                "residue_index",
                "token_index",
                "aatype",
            )
        },
        "mask": "seq_mask",
        **{
            f: f
            for f in (
                "entity_id",
                "asym_id",
                "sym_id",
                "seq_length",
                "is_protein",
                "is_rna",
                "is_dna",
                "is_ligand",
                "is_nonstandard_polymer_chain",
                "is_water",
            )
        },
    }
    _OPTIONAL: ClassVar[dict[str, str]] = {"lm_embeddings": "lm_embeddings"}


@dataclasses.dataclass(frozen=True)
class RefStructure(_Group):
    """Reference conformer per token slot ([N, A] or [N, A, k]).

    positions (float, [N, A, 3]), mask, element (int), charge (float),
    atom_name_chars ([N, A, 4] character codes) and ref_space_uid (which slots
    share one reference frame).
    """

    positions: torch.Tensor
    mask: torch.Tensor
    element: torch.Tensor
    charge: torch.Tensor
    atom_name_chars: torch.Tensor
    ref_space_uid: torch.Tensor
    #: Chiral plane pairs as flat (token * atoms_per_token + slot) indices,
    #: [n, 4], and their signed target dihedrals, [n]; see ``chirality``. Only
    #: the family that embeds chirality gradients is given them.
    chiral_centres: torch.Tensor | None = None
    chiral_dihedrals: torch.Tensor | None = None

    _KEYS: ClassVar[dict[str, str]] = {
        "positions": "ref_pos",
        "mask": "ref_mask",
        "element": "ref_element",
        "charge": "ref_charge",
        "atom_name_chars": "ref_atom_name_chars",
        "ref_space_uid": "ref_space_uid",
    }
    _OPTIONAL: ClassVar[dict[str, str]] = {
        "chiral_centres": chirality.CENTRES,
        "chiral_dihedrals": chirality.DIHEDRALS,
    }


@dataclasses.dataclass(frozen=True)
class PredictedStructureInfo(_Group):
    """Which dense atom slots exist, and each token's centre atom."""

    atom_mask: torch.Tensor
    residue_center_index: torch.Tensor

    _KEYS: ClassVar[dict[str, str]] = {
        "atom_mask": "pred_dense_atom_mask",
        "residue_center_index": "residue_center_index",
    }


@dataclasses.dataclass(frozen=True)
class PolymerLigandBondInfo(_Group):
    """Gathers from tokens and from dense token atoms to polymer-ligand bonds."""

    tokens_to_polymer_ligand_bonds: atom_layout.GatherInfo
    token_atoms_to_bonds: atom_layout.GatherInfo

    _GATHERS: ClassVar[dict[str, str]] = {
        "tokens_to_polymer_ligand_bonds": "tokens_to_polymer_ligand_bonds",
        "token_atoms_to_bonds": "token_atoms_to_polymer_ligand_bonds",
    }


@dataclasses.dataclass(frozen=True)
class LigandLigandBondInfo(_Group):
    """Gather from tokens to ligand-ligand bonds, with optional bond orders."""

    tokens_to_ligand_ligand_bonds: atom_layout.GatherInfo
    #: One bond-order code per gather row (see ``bond_orders``), for the family
    #: that embeds bond orders. AF3's featurisation publishes none; absent, every
    #: ligand bond reads as single.
    bond_order: torch.Tensor | None = None

    _GATHERS: ClassVar[dict[str, str]] = {
        "tokens_to_ligand_ligand_bonds": "tokens_to_ligand_ligand_bonds",
    }
    _OPTIONAL: ClassVar[dict[str, str]] = {"bond_order": bond_orders.KEY}


@dataclasses.dataclass(frozen=True)
class PseudoBetaInfo(_Group):
    """Gather from dense token atoms to each token's pseudo-beta atom."""

    token_atoms_to_pseudo_beta: atom_layout.GatherInfo

    _GATHERS: ClassVar[dict[str, str]] = {
        "token_atoms_to_pseudo_beta": "token_atoms_to_pseudo_beta",
    }


@dataclasses.dataclass(frozen=True)
class AtomCrossAtt(_Group):
    """Gathers between dense token atoms, flat query blocks and key windows."""

    token_atoms_to_queries: atom_layout.GatherInfo
    tokens_to_queries: atom_layout.GatherInfo
    tokens_to_keys: atom_layout.GatherInfo
    queries_to_keys: atom_layout.GatherInfo
    queries_to_token_atoms: atom_layout.GatherInfo

    _GATHERS: ClassVar[dict[str, str]] = {
        name: name
        for name in (
            "token_atoms_to_queries",
            "tokens_to_queries",
            "tokens_to_keys",
            "queries_to_keys",
            "queries_to_token_atoms",
        )
    }


@dataclasses.dataclass(frozen=True)
class ConvertModelOutput(_Group):
    """Placeholder group: output structures stay outside tensor batches."""


@dataclasses.dataclass(frozen=True)
class Frames(_Group):
    """Mask of tokens with a valid backbone frame."""

    mask: torch.Tensor

    _KEYS: ClassVar[dict[str, str]] = {"mask": "frames_mask"}
