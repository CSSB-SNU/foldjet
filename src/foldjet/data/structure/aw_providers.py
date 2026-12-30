"""Namespaces :mod:`foldjet.data.structure.aw_compat` serves for the atomworks / biotite names RFD4 reaches.

Each ``@provide("module")`` function returns the attributes of that module name; everything else
under the two packages is a stub (raises when called). Implementations live in the structure core
(atomarray, tokens, plus, ...), not here.
"""

from __future__ import annotations

import importlib
from enum import IntEnum
from typing import Any

import numpy as np

from foldjet.data.structure import _aw_constants as K
from foldjet.data.structure.aw_compat import provide
from foldjet.data.structure.tokens import (
    apply_and_spread_token_wise,
    apply_residue_wise,
    apply_segment_wise,
    apply_token_wise,
    get_token_count,
    get_token_starts,
    spread_residue_wise,
    spread_token_wise,
)

ChainType = IntEnum("ChainType", K.CHAINTYPE_MEMBERS)
ChainType.__module__ = "atomworks.enums"


def _chain_group(name: str):
    return classmethod(lambda cls: list(ChainTypeInfo.groups[name]))


class ChainTypeInfo:
    """Groups of chain types (``PROTEINS``, ``NUCLEIC_ACIDS``, ...)."""

    for _k, _names in K.CHAIN_TYPE_INFO.items():
        if _names and all(n in ChainType.__members__ for n in _names):
            locals()[_k] = [ChainType[n] for n in _names]
        else:
            locals()[_k] = _names
    del _k, _names


class ChiralType(IntEnum):
    """Coordination geometry of a stereogenic centre (values are RDKit's chiral tags)."""

    NOT_CHIRAL = 0
    TETRAHEDRAL_CW = 1
    TETRAHEDRAL_CCW = 2
    OTHER = 3
    TETRAHEDRAL = 4
    ALLENE = 5
    SQUARE_PLANAR = 6
    TRIGONAL_BIPYRAMIDAL = 7
    OCTAHEDRAL = 8

    def to_geometry(self) -> str:
        return {
            1: "tetrahedral",
            2: "tetrahedral",
            4: "tetrahedral",
            6: "square_planar",
            7: "trigonal_bipyramidal",
            8: "octahedral",
        }.get(int(self), "")

    def is_tetrahedral(self) -> bool:
        return int(self) in (1, 2, 4)

    def is_stereogenic(self) -> bool:
        return int(self) in (1, 2, 6, 7, 8)


@provide("atomworks.common")
def _common() -> dict[str, Any]:
    return {"exists": lambda x: x is not None}


@provide("atomworks.enums")
def _enums() -> dict[str, Any]:
    return {
        "ChainType": ChainType,
        "ChainTypeInfo": ChainTypeInfo,
        "ChiralType": ChiralType,
    }


@provide("atomworks.constants")
def _constants() -> dict[str, Any]:
    from foldjet.data.structure.atomarray import BondType

    ns = {
        k: v for k, v in vars(K).items() if k.isupper() and not k.endswith("_MEMBERS")
    }
    ns["BIOTITE_BOND_TYPE_TO_BOND_ORDER"] = {
        BondType[n]: o for n, o in K.BIOTITE_BOND_TYPE_TO_BOND_ORDER.items()
    }
    return ns


def _token_ns() -> dict[str, Any]:
    return {
        "get_token_starts": get_token_starts,
        "get_token_count": get_token_count,
        "apply_token_wise": apply_token_wise,
        "spread_token_wise": spread_token_wise,
        "apply_and_spread_token_wise": apply_and_spread_token_wise,
    }


provide("atomworks.ml.utils.token")(_token_ns)


def get_residue_starts(array: Any, add_exclusive_stop: bool = False) -> np.ndarray:
    return array.get_residue_starts(add_exclusive_stop=add_exclusive_stop)


def get_segments(array: Any) -> np.ndarray:
    return array.get_residue_starts(add_exclusive_stop=True)


@provide("atomworks.io.utils.selection")
def _selection() -> dict[str, Any]:
    return {
        "get_residue_starts": get_residue_starts,
        "get_segments": get_segments,
        "get_annotation_categories": _categories,
    }


@provide("atomworks.io.utils.scatter")
def _scatter() -> dict[str, Any]:
    from foldjet.data.structure import aw_train_transforms as T

    return {
        "apply_segment_wise": apply_segment_wise,
        "spread_segment_wise": T._spread_segment_wise,
        "apply_and_spread_segment_wise": T._apply_and_spread_segment_wise,
        **_scatter_ns(),
    }


def _structure_ns() -> dict[str, Any]:
    from foldjet.data.structure import atomarray as A
    from foldjet.data.structure.aw_geom import (
        AffineTransformation,
        superimpose,
    )

    return {
        "superimpose": superimpose,
        "info": importlib.import_module("biotite.structure.info"),
        "bonds": importlib.import_module("biotite.structure.bonds"),
        "AffineTransformation": AffineTransformation,
        "AtomArray": A.AtomArray,
        "AtomArrayStack": importlib.import_module(
            "foldjet.data.structure.aw_prep"
        ).AtomArrayStack,
        "BondList": A.BondList,
        "BondType": A.BondType,
        "concatenate": A.concatenate,
        "get_residue_starts": get_residue_starts,
        "spread_residue_wise": spread_residue_wise,
        "apply_residue_wise": apply_residue_wise,
        "get_residue_count": lambda a: len(a.get_residue_starts()),
        **_metric_ns(),
    }


for _m in (
    "biotite.structure",
    "biotite.structure.atoms",
    "biotite.structure.bonds",
    "biotite.structure.residues",
):
    provide(_m)(_structure_ns)


# --- ChainType group accessors (``ChainType.get_proteins()`` ...)
ChainTypeInfo.groups = {
    k: v for k, v in vars(ChainTypeInfo).items() if k.isupper() and isinstance(v, list)
}
for _meth, _grp in (
    ("get_proteins", "PROTEINS"),
    ("get_nucleic_acids", "NUCLEIC_ACIDS"),
    ("get_polymers", "POLYMERS"),
    ("get_non_polymers", "NON_POLYMERS"),
):
    setattr(ChainType, _meth, _chain_group(_grp))


# --- annotator / standard annotations / conditions / atom_array_plus
def _annotator_ns() -> dict[str, Any]:
    from foldjet.data.structure import aw_annotator as M

    return {
        n: getattr(M, n)
        for n in (
            "ANNOTATOR_REGISTRY",
            "_register_lazy_annotator",
            "_requires_annotations",
            "ensure_annotations",
            "remove_annotations",
            "clear_generated_annotations",
        )
    }


for _m in (
    "atomworks.io.utils.annotator",
    "atomworks.ml.utils.annotator",
    "atomworks.ml.conditions.annotator",
):
    provide(_m)(_annotator_ns)


def _plus_ns() -> dict[str, Any]:
    from foldjet.data.structure import plus as P

    return {
        n: getattr(P, n)
        for n in (
            "Level",
            "StandardAnnotationBase",
            "STANDARD_ANNOTATIONS",
            "S_SEGMIN",
            "S_SEGMAX",
            "S_ATM",
            "AtomArrayPlus",
            "as_atom_array_plus",
        )
    }


provide("atomworks.io.utils.standard_annotations.base")(_plus_ns)
provide("atomworks.io.utils.standard_annotations")(_plus_ns)


@provide("atomworks.io.utils.atom_array_plus")
def _aap() -> dict[str, Any]:
    from foldjet.data.structure import plus as P

    return {
        "AtomArrayPlus": P.AtomArrayPlus,
        "AnnotationList2D": P.AnnotationList2D,
        "as_atom_array_plus": P.as_atom_array_plus,
        "has_annotation": P.has_annotation,
        **_aw_plus_funcs(),
        "stack_atom_array_plus": _stack_plus(),
        "as_atom_array_plus_stack": _stack_plus(),
        "AtomArrayPlusStack": _stack_cls(),
    }


def _conditions_ns() -> dict[str, Any]:
    from foldjet.data.structure import plus as P

    return {
        "C_SEQ": P.C_SEQ,
        "C_CRD": P.C_CRD,
        "C_IDX": P.C_IDX,
        "C_NTR": P.C_NTR,
        "C_CTR": P.C_CTR,
        "ConditionBase": P.ConditionBase,
        "CONDITIONS": P.CONDITIONS,
    }


provide("atomworks.ml.conditions")(_conditions_ns)
provide("atomworks.ml.conditions.base")(_conditions_ns)


@provide("atomworks.ml.encoding_definitions")
def _encdef() -> dict[str, Any]:
    from foldjet.data.structure.aw_encoding import TokenEncoding

    return {"TokenEncoding": TokenEncoding}


@provide("atomworks.io.utils.ccd")
def _ccd() -> dict[str, Any]:
    from foldjet.data.structure import (
        aw_ccd,
        aw_funcs,
    )

    return {
        "get_chem_comp_type": aw_ccd.get_chem_comp_type,
        "get_polymerization_atoms": aw_funcs.get_polymerization_atoms,
    }


@provide("atomworks.io.config")
def _config() -> dict[str, Any]:
    from foldjet.data.structure import aw_parse as M

    return {"ParseConfig": M.ParseConfig, "PrepareConfig": M.PrepareConfig}


@provide("atomworks.io.utils.io_utils")
def _io_utils() -> dict[str, Any]:
    from foldjet.data.structure import aw_parse as M
    from foldjet.data.structure import cif_out as W

    return {
        "CIF_LIKE_EXTENSIONS": M.CIF_LIKE_EXTENSIONS,
        "CIFWriteConfig": M.CIFWriteConfig,
        "to_cif_file": W.to_cif_file,
        "to_cif_string": lambda *a, **k: W.to_cif_text(*a, **k).decode(),
    }


def _funcs(*names: str):
    def ns() -> dict[str, Any]:
        from foldjet.data.structure import aw_funcs as M

        return {n: getattr(M, n) for n in names}

    return ns


def _train_t(*names: str):
    def ns() -> dict[str, Any]:
        from foldjet.data.structure import aw_train_transforms as M

        return {n: getattr(M, n) for n in names}

    return ns


provide("atomworks.ml.transforms.af3_reference_molecule")(
    _funcs("_encode_atom_names_like_af3")
)
provide("atomworks.ml.transforms.filters")(
    lambda: {
        **_funcs(
            "polymer_terminal_oxygen_mask",
            "remove_protein_terminal_oxygen",
            "remove_nucleic_acid_terminal_oxygen",
        )(),
        **_transform_ns(
            "RemoveHydrogens", "RemoveTerminalOxygen", "RemoveNucleicAcidTerminalOxygen"
        )(),
        **_train_t(
            "FilterToSpecifiedPNUnits",
            "HandleUndesiredResTokens",
            "RemovePolymersWithTooFewResolvedResidues",
            "RemoveUnresolvedPNUnits",
            "remove_unresolved_pn_units",
        )(),
    }
)
provide("atomworks.ml.utils.condition")(
    _funcs("default_annotations_and_conditions_from_registry")
)
provide("atomworks.ml.transforms.encoding")(
    _funcs("atom_array_to_encoded_resnames", "atom_array_from_encoding")
)

provide("atomworks.io.template")(_funcs("get_empty_ccd_template"))


def _categories(array: Any, n_body: Any = 1) -> list[str]:
    """Annotation names of ``array`` at one body order (plain arrays have only 1-body ones)."""
    if hasattr(array, "_system"):
        return array.get_annotation_categories(n_body)
    return array.get_annotation_categories() if n_body in (1, "all", None) else []


def _aw_plus_funcs() -> dict[str, Any]:
    from foldjet.data.structure import aw_funcs as M

    return {
        n: getattr(M, n)
        for n in ("insert_atoms", "concatenate_any", "concatenate_atom_array_plus")
    }


@provide("biotite.structure.info")
def _info() -> dict[str, Any]:
    from foldjet.data.structure import aw_funcs as M

    return {"standardize_order": M.standardize_order}


@provide("biotite.structure.bonds")
def _bonds_ns() -> dict[str, Any]:
    from foldjet.data.structure import aw_funcs as M

    return {**_structure_ns(), "connect_via_residue_names": M.connect_via_residue_names}


# --- ChainType helpers upstream code calls (own definitions)
def _as_enum(cls, value):
    if isinstance(value, cls):
        return value
    if isinstance(value, str):
        return (
            cls[value.upper()] if value.upper() in cls.__members__ else cls(int(value))
        )
    return cls(int(value))


ChainType.as_enum = classmethod(_as_enum)
ChainType.is_polymer = lambda self: self in ChainTypeInfo.POLYMERS
# the atoms that join neighbouring residues: (leaving, entering)
ChainTypeInfo.ATOMS_AT_POLYMER_BOND = {
    ChainType.POLYPEPTIDE_D: ("C", "N"),
    ChainType.POLYPEPTIDE_L: ("C", "N"),
    ChainType.CYCLIC_PSEUDO_PEPTIDE: ("C", "N"),
    ChainType.RNA: ("O3'", "P"),
    ChainType.DNA: ("O3'", "P"),
    ChainType.DNA_RNA_HYBRID: ("O3'", "P"),
}


@provide("atomworks.ml.utils.expandable_segment")
def _expseg() -> dict[str, Any]:
    from foldjet.data.structure import aw_expseg as M

    return {
        "insert_expandable_segment": M.insert_expandable_segment,
        "realize_expandable_segments": M.realize_expandable_segments,
    }


def _ids_ns() -> dict[str, Any]:
    from foldjet.data.structure import aw_funcs as F
    from foldjet.data.structure import aw_ids as M
    from foldjet.data.structure.aw_metrics import ensure_atom_array_stack

    return {
        "add_iid_annotations": F.add_iid_annotations,
        "add_id_and_entity_annotations": M.add_id_and_entity_annotations,
        "ensure_atom_array_stack": ensure_atom_array_stack,
    }


provide("atomworks.io.transforms.atom_array")(_ids_ns)


@provide("atomworks.io.parser")
def _parser() -> dict[str, Any]:
    from foldjet.data.structure import aw_prep as M

    return {"parse": M.parse, "parse_atom_array": M.parse_atom_array}


def _transform_ns(*names: str):
    def ns() -> dict[str, Any]:
        from foldjet.data.structure import aw_transforms as M

        return {n: getattr(M, n) for n in names}

    return ns


provide("atomworks.ml.transforms.base")(
    _transform_ns(
        "Transform",
        "Compose",
        "TransformedDict",
        "TransformPipelineError",
        "convert_to_torch",
        "ListBuilder",
        "AddData",
        "RemoveKeys",
        "SubsetToKeys",
        "Identity",
        "RaiseError",
        "RaiseOnCondition",
        "ApplyFunction",
        "ConditionalRoute",
        "RandomRoute",
        "ConvertToTorch",
    )
)
provide("atomworks.ml.transforms.atom_array")(
    lambda: {
        **_funcs("add_global_token_id_annotation", "add_global_atom_id_annotation")(),
        **_transform_ns(
            "AddGlobalAtomIdAnnotation",
            "AddGlobalTokenIdAnnotation",
            "AddWithinPolyResIdxAnnotation",
            "CopyAnnotation",
            "ApplyFunctionToAtomArray",
        )(),
    }
)
provide("atomworks.ml.transforms.atomize")(_transform_ns("AtomizeByCCDName"))
provide("atomworks.ml.transforms.covalent_modifications")(
    _transform_ns("AnnotateCovalentModifications")
)
provide("atomworks.ml.transforms._checks")(
    _transform_ns(
        "check_atom_array_annotation",
        "check_contains_keys",
        "check_is_instance",
        "check_nonzero_length",
        "check_atom_array_has_bonds",
    )
)
provide("atomworks.ml.utils.geometry")(
    _transform_ns("random_rigid_augmentation", "get_random_rots")
)
provide("atomworks.ml.transforms.dssp")(_transform_ns("SSEnum"))


@provide("atomworks.ml.transforms.realize_expandable_segments")
def _realize() -> dict[str, Any]:
    from foldjet.data.structure import aw_transforms as M

    return {"RealizeExpandableSegments": M.RealizeExpandableSegments}


@provide("atomworks.ml.datasets")
def _datasets() -> dict[str, Any]:
    from foldjet.data.structure import aw_datasets as M

    return {
        "MolecularDataset": M.MolecularDataset,
        "PandasDataset": M.PandasDataset,
        "FileDataset": M.FileDataset,
        "ConcatDatasetWithID": M.ConcatDatasetWithID,
        "FallbackDatasetWrapper": M.FallbackDatasetWrapper,
        "get_row_and_index_by_example_id": M.get_row_and_index_by_example_id,
    }


@provide("atomworks.ml.datasets.concat_dataset")
def _concat_dataset() -> dict[str, Any]:
    from foldjet.data.structure import aw_datasets as M

    return {
        "ConcatDatasetWithID": M.ConcatDatasetWithID,
        "FallbackDatasetWrapper": M.FallbackDatasetWrapper,
        "get_row_and_index_by_example_id": M.get_row_and_index_by_example_id,
    }


@provide("atomworks.ml.datasets.loaders")
def _dataset_loaders() -> dict[str, Any]:
    from foldjet.data.structure import aw_datasets as M

    return {
        "create_base_loader": M.create_base_loader,
        "create_structure_loader": M.create_structure_loader,
    }


@provide("atomworks.ml.datasets.loaders.cif")
def _dataset_loaders_cif() -> dict[str, Any]:
    from foldjet.data.structure import aw_datasets as M

    return {
        "create_base_loader": M.create_base_loader,
        "create_structure_loader": M.create_structure_loader,
        "_resolve_parse_config": M._resolve_parse_config,
    }


@provide("atomworks.ml.samplers")
def _samplers() -> dict[str, Any]:
    from foldjet.data.structure import aw_datasets as M

    return {
        "DistributedMixedSampler": M.DistributedMixedSampler,
        "MixedSampler": M.MixedSampler,
        "FallbackSamplerWrapper": M.FallbackSamplerWrapper,
        "LazyWeightedRandomSampler": M.LazyWeightedRandomSampler,
        "LoadBalancedDistributedSampler": M.LoadBalancedDistributedSampler,
        "calculate_weights_for_pdb_dataset_df": M.calculate_weights_for_pdb_dataset_df,
        "calculate_weights_by_inverse_cluster_size": M.calculate_weights_by_inverse_cluster_size,
        "set_sampler_epoch": M.set_sampler_epoch,
    }


provide("atomworks.ml.transforms.design_task")(
    _train_t("DesignTaskABC", "SampleDesignTask")
)
provide("atomworks.ml.transforms.bfactor_conditioned_transforms")(
    _train_t("SetOccToZeroOnBfactor")
)
provide("atomworks.ml.transforms.mirror_transform")(_train_t("RandomlyMirrorInputs"))
provide("atomworks.ml.transforms.random_atomize_residues")(
    _train_t("RandomAtomizeResidues")
)
provide("atomworks.ml.transforms.sasa")(
    _train_t("calculate_atomwise_sasa", "calculate_atomwise_rasa")
)
provide("atomworks.ml.transforms.crop")(
    lambda: {
        **_train_t(
            "CropContiguousLikeAF3",
            "CropSpatialLikeAF3",
            "compute_local_hash",
            "get_spatial_crop_center",
            "resize_crop_info_if_too_many_atoms",
            "sample_dynamic_crop_size",
        )(),
        "get_token_count": _token_ns()["get_token_count"],
    }
)
provide("atomworks.ml.transforms.mask_generator")(
    _train_t(
        "SampleSeed",
        "SampleUniformly",
        "SampleWithPotential",
        "SampleTipAtomUniformly",
        "SampleTipAtomWithPotential",
        "GrowMask",
        "GrowToSegment",
        "GrowToSegmentIsland",
        "GrowToTokenIsland",
        "GrowByHoppingAlongBondGraph",
        "CheckBudget",
        "CheckAtomBudget",
        "CheckResidueBudget",
        "CheckTokenBudget",
        "sample_mask_via_seed_grow_merge",
    )
)
provide("atomworks.ml.utils.numpy")(_train_t("unique_by_first_occurrence"))
provide("atomworks.io.utils.atom_array")(_train_t("apply_and_spread"))


def _query_ns(*names: str):
    def ns() -> dict[str, Any]:
        from foldjet.data.structure import aw_query as M

        return {n: getattr(M, n) for n in names}

    return ns


provide("atomworks.io.utils.query")(
    _query_ns(
        "QueryExpression",
        "AtomSelection",
        "AtomSelectionStack",
        "query",
        "mask",
        "idxs",
    )
)
provide("atomworks.io.utils.chain")(_query_ns("create_chain_id_generator"))


@provide("atomworks.ml.utils.nested_dict")
def _nested() -> dict[str, Any]:
    from foldjet.data.structure import aw_query as M

    return {
        "flatten": M.flatten,
        "unflatten": M.unflatten,
        "get": M.get,
        "getitem": M.getitem,
        "set": M.set_nested,
    }


@provide("atomworks.io.utils.sequence")
def _sequence() -> dict[str, Any]:
    def aa_chem_comp_3to1(standard_only: bool = False) -> dict[str, str]:
        if not standard_only:
            message = "aa_chem_comp_3to1(standard_only=False) needs the CCD one-letter table (not built natively)"
            raise NotImplementedError(message)
        return dict(zip(K.STANDARD_AA, K.STANDARD_AA_ONE_LETTER, strict=True))

    return {"aa_chem_comp_3to1": aa_chem_comp_3to1}


@provide("atomworks.ml.utils.error")
def _error() -> dict[str, Any]:
    from foldjet.data.structure import aw_metrics

    return {"context": aw_metrics.error_context}


@provide("atomworks.io.utils.bonds")
def _bonds_utils() -> dict[str, Any]:
    from foldjet.data.structure import aw_metrics

    return {"filter_bonds_by_distance": aw_metrics.filter_bonds_by_distance}


def _metric_ns() -> dict[str, Any]:
    from foldjet.data.structure import aw_metrics as M
    from foldjet.data.structure.geom import CellList

    return {
        "CellList": CellList,
        "rmsd": M.rmsd,
        "annotate_sse": M.annotate_sse,
        "filter_amino_acids": M.filter_amino_acids,
        "distance": M.distance,
        "angle": M.angle,
        "dihedral": M.dihedral,
    }


def _stack_cls() -> type:
    from foldjet.data.structure.aw_prep import AtomArrayStack

    return AtomArrayStack


def _stack_plus() -> Any:
    from foldjet.data.structure.aw_metrics import ensure_atom_array_stack

    return ensure_atom_array_stack


def _scatter_ns() -> dict[str, Any]:
    from foldjet.data.structure import aw_metrics as M

    return {
        n: getattr(M, n)
        for n in (
            "get_segments",
            "get_groups",
            "apply_group_wise",
            "spread_group_wise",
            "apply_and_spread_group_wise",
            "safe_scatter",
        )
    }


@provide("atomworks.ml.transforms.symmetry")
def _symmetry() -> dict[str, Any]:
    from foldjet.data.structure import aw_metrics as M

    return {"find_automorphisms_with_networkx": M.find_automorphisms_with_networkx}


@provide("atomworks.ml.transforms.interactions")
def _interactions() -> dict[str, Any]:
    from foldjet.data.structure import aw_interactions as M

    return {
        name: getattr(M, name)
        for name in (
            "AnnotateInteractions",
            "annotate_interactions",
            "InteractionType",
            "HBondRole",
            "ChargedRole",
            "MetalRole",
            "PiCationRole",
        )
    }
