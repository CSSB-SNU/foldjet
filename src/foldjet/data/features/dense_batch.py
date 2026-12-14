"""The dense graph's input: every feature group of one example."""

import dataclasses
from typing import Self

import torch

from foldjet.data.features import dense as fg


@dataclasses.dataclass(frozen=True)
class Batch:
    """All feature groups of one featurised example (see ``dense``)."""

    msa: fg.MSA
    templates: fg.Templates
    token_features: fg.TokenFeatures
    ref_structure: fg.RefStructure
    predicted_structure_info: fg.PredictedStructureInfo
    polymer_ligand_bond_info: fg.PolymerLigandBondInfo
    ligand_ligand_bond_info: fg.LigandLigandBondInfo
    pseudo_beta_info: fg.PseudoBetaInfo
    atom_cross_att: fg.AtomCrossAtt
    convert_model_output: fg.ConvertModelOutput
    frames: fg.Frames
    #: (num_tokens, num_tokens, c_pair) for the one family that folds from a
    #: protein language model. It rides the batch rather than the graph because
    #: the shim that builds it is a SEPARATE graph -- the last few layers of a
    #: 6.35B-parameter tower, not part of AF3's. What the graph then does with
    #: it, the per-pass dropout and the four-block encoder, is ordinary pair
    #: work and stays in the trunk. None for every other family.
    lm_pair: torch.Tensor | None = None
    #: (num_tokens, num_tokens, 5) OpenDDE-v2 distance-constraint pair feature
    #: on the residue tokens of the trunk (``DenseSpec.distance_constraint_channels``).
    #: None: no constraint, and the embedder adds nothing.
    distance_constraint: torch.Tensor | None = None

    @property
    def num_res(self) -> int:
        """Number of tokens."""
        return self.token_features.aatype.shape[-1]

    @classmethod
    def _groups(cls) -> list[dataclasses.Field]:
        return [
            f
            for f in dataclasses.fields(cls)
            if f.name not in ("lm_pair", "distance_constraint")
        ]

    @classmethod
    def from_data_dict(cls, batch: fg.BatchDict) -> Self:
        """Split a flat feature mapping into its groups."""
        types = {
            "msa": fg.MSA,
            "templates": fg.Templates,
            "token_features": fg.TokenFeatures,
            "ref_structure": fg.RefStructure,
            "predicted_structure_info": fg.PredictedStructureInfo,
            "polymer_ligand_bond_info": fg.PolymerLigandBondInfo,
            "ligand_ligand_bond_info": fg.LigandLigandBondInfo,
            "pseudo_beta_info": fg.PseudoBetaInfo,
            "atom_cross_att": fg.AtomCrossAtt,
            "convert_model_output": fg.ConvertModelOutput,
            "frames": fg.Frames,
        }
        parts = {f.name: types[f.name].from_data_dict(batch) for f in cls._groups()}
        return cls(
            **parts,
            lm_pair=batch.get("lm_pair"),
            distance_constraint=batch.get("distance_constraint"),
        )

    def as_data_dict(self) -> fg.BatchDict:
        """Merge the groups into one flat feature mapping (``lm_pair`` excluded)."""
        flat: fg.BatchDict = {}
        for f in self._groups():
            flat.update(getattr(self, f.name).as_data_dict())
        return flat
