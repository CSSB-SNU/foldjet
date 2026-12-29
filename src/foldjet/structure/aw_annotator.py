"""Lazy annotation generators (``ensure_annotations``) for the annotations RFD4 asks for.

Registry semantics follow atomworks' annotator: a generator runs only when the annotation is
absent, may require others first, and its result is stored on the array in place. A name with no
generator and no StandardAnnotation raises ``ValueError``. Annotations that need a chemistry
database beyond the tables here (``chiral_type``, ``stereogenic_bond_atoms``) read
:mod:`foldjet.structure.aw_stereo`.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import numpy as np

from foldjet.config import get_config
from foldjet.structure import _aw_constants as K
from foldjet.structure.plus import STANDARD_ANNOTATIONS, has_annotation
from foldjet.structure.tokens import (
    apply_segment_wise,
    get_token_starts,
    spread_segment_wise,
)

ANNOTATOR_REGISTRY: dict[str, Callable[[Any], None]] = {}


def _register_lazy_annotator(name: str) -> Callable:
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(array: Any) -> None:  # noqa: ANN401
            if not has_annotation(array, name, "all"):
                values = fn(array)
                if np.ndim(values) == 0:
                    array.set_annotation(name, values, n_body=0)
                else:
                    array.set_annotation(name, values)

        ANNOTATOR_REGISTRY[name] = wrapper
        return wrapper

    return decorator


def _requires_annotations(*names: str) -> Callable:
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(array: Any, *a: Any, **k: Any) -> Any:  # noqa: ANN401
            for name in names:
                _ensure_single_annotation(array, name)
            return fn(array, *a, **k)

        return wrapper

    return decorator


def _resolve_standard_annotation(name: str) -> type | None:
    for cls in STANDARD_ANNOTATIONS:
        if name in (cls.name, cls.full_name, *cls.aliases):
            return cls
    return None


def _ensure_single_annotation(array: Any, name: str) -> None:  # noqa: ANN401
    if has_annotation(array, name, "all"):
        return
    if name in ANNOTATOR_REGISTRY:
        ANNOTATOR_REGISTRY[name](array)
        return
    cls = _resolve_standard_annotation(name)
    if cls is None:
        message = f"No generator found for annotation: {name}"
        raise ValueError(message)
    cls.set_annotation(array, cls.annotation(array, default="generate"))


def ensure_annotations(array: Any, *names: str) -> None:  # noqa: ANN401
    """Generate the named annotations that are absent, in place."""
    for name in names:
        _ensure_single_annotation(array, name)


def remove_annotations(array: Any, *names: str) -> None:  # noqa: ANN401
    """Remove annotations (absent ones are skipped)."""
    for name in names:
        for n_body in (1, 0):
            if name in array.get_annotation_categories(n_body):
                if n_body == 1:
                    array.del_annotation(name)
                else:
                    array.del_annotation(name, n_body=0)
                break


def clear_generated_annotations(array: Any) -> None:  # noqa: ANN401
    remove_annotations(array, *ANNOTATOR_REGISTRY)


def _isin(col: np.ndarray, values: Any) -> np.ndarray:  # noqa: ANN401
    return np.isin(col, list(values))


def group_values(group: str) -> list[int]:
    from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

    names = K.CHAIN_TYPE_INFO[group]
    return [ChainType[n] for n in names]


@_register_lazy_annotator("chain_type")
def chain_type(array: Any) -> np.ndarray:  # noqa: ANN401
    message = (
        "deriving chain_type from residues (atomworks build_chain_info) has no native implementation; "
        "the array must carry a chain_type annotation"
    )
    raise NotImplementedError(message)


@_register_lazy_annotator("is_protein")
@_requires_annotations("chain_type")
def is_protein(a: Any) -> np.ndarray:  # noqa: ANN401
    return np.isin(a.chain_type, group_values("PROTEINS"))


@_register_lazy_annotator("is_nucleic_acid")
@_requires_annotations("chain_type")
def is_nucleic_acid(a: Any) -> np.ndarray:  # noqa: ANN401
    return np.isin(a.chain_type, group_values("NUCLEIC_ACIDS"))


@_register_lazy_annotator("is_dna")
@_requires_annotations("chain_type")
def is_dna(a: Any) -> np.ndarray:  # noqa: ANN401
    from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

    return np.asarray(a.chain_type) == int(ChainType.DNA)


@_register_lazy_annotator("is_rna")
@_requires_annotations("chain_type")
def is_rna(a: Any) -> np.ndarray:  # noqa: ANN401
    from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

    return np.asarray(a.chain_type) == int(ChainType.RNA)


@_register_lazy_annotator("is_polymer")
@_requires_annotations("chain_type")
def is_polymer(a: Any) -> np.ndarray:  # noqa: ANN401
    return np.isin(a.chain_type, group_values("POLYMERS"))


@_register_lazy_annotator("is_ligand")
@_requires_annotations("chain_type")
def is_ligand(a: Any) -> np.ndarray:  # noqa: ANN401
    return np.isin(a.chain_type, group_values("NON_POLYMERS"))


def _res_in(name: str, residues: Any) -> None:  # noqa: ANN401
    _register_lazy_annotator(name)(lambda a: np.isin(a.res_name, list(residues)))


_res_in("is_standard_aa", K.STANDARD_AA)
_res_in("is_standard_or_unknown_aa", [*K.STANDARD_AA, K.UNKNOWN_AA])
_res_in("is_standard_rna", K.STANDARD_RNA)
_res_in("is_standard_dna", K.STANDARD_DNA)
_res_in("is_standard_or_unknown_dna", [*K.STANDARD_DNA, K.UNKNOWN_DNA])
_res_in("is_standard_or_unknown_rna", [*K.STANDARD_RNA, K.UNKNOWN_RNA])
_res_in("is_pyrimidine", K.STANDARD_PYRIMIDINE_RESIDUES)
_res_in("is_purine", K.STANDARD_PURINE_RESIDUES)
_res_in("is_metal", K.METAL_ELEMENTS)


def _masked(name: str, base: str, chain: str) -> None:
    @_register_lazy_annotator(name)
    @_requires_annotations("chain_type", base)
    def gen(a: Any) -> np.ndarray:  # noqa: ANN401
        from foldjet.structure.aw_providers import ChainType  # noqa: PLC0415

        return a.get_annotation(base) | ((a.res_name == K.MASKED) & (np.asarray(a.chain_type) == int(ChainType[chain])))


_masked("is_standard_unknown_or_masked_aa", "is_standard_or_unknown_aa", "POLYPEPTIDE_L")
_masked("is_standard_unknown_or_masked_dna", "is_standard_or_unknown_dna", "DNA")
_masked("is_standard_unknown_or_masked_rna", "is_standard_or_unknown_rna", "RNA")


def _backbone(name: str, parent: str, atoms: Any) -> None:  # noqa: ANN401
    @_register_lazy_annotator(name)
    @_requires_annotations(parent)
    def gen(a: Any) -> np.ndarray:  # noqa: ANN401
        return a.get_annotation(parent) & np.isin(a.atom_name, list(atoms))


_backbone("is_protein_backbone", "is_protein", K.PROTEIN_BACKBONE_ATOM_NAMES)
_backbone("is_rna_backbone", "is_rna", K.RNA_BACKBONE_ATOM_NAMES)
_backbone("is_dna_backbone", "is_dna", K.DNA_BACKBONE_ATOM_NAMES)
_backbone("is_nucleic_acid_backbone", "is_nucleic_acid", K.NUCLEIC_ACID_BACKBONE_ATOM_NAMES)


@_register_lazy_annotator("is_protein_sidechain")
@_requires_annotations("is_protein")
def is_protein_sidechain(a: Any) -> np.ndarray:  # noqa: ANN401
    return a.get_annotation("is_protein") & ~np.isin(a.atom_name, list(K.PROTEIN_BACKBONE_ATOM_NAMES))


@_register_lazy_annotator("is_tip_atom")
def is_tip_atom(a: Any) -> np.ndarray:  # noqa: ANN401
    out = np.zeros(len(a), bool)
    for res, names in K.STANDARD_AA_TIP_ATOM_NAMES.items():
        out |= (a.res_name == res) & np.isin(a.atom_name, list(names))
    return out


@_register_lazy_annotator("is_res_start")
def is_res_start(a: Any) -> np.ndarray:  # noqa: ANN401
    out = np.zeros(len(a), bool)
    out[a.get_residue_starts()] = True
    return out


@_register_lazy_annotator("is_chain_start")
def is_chain_start(a: Any) -> np.ndarray:  # noqa: ANN401
    out = np.zeros(len(a), bool)
    out[a.get_chain_starts()] = True
    return out


def _segments(a: Any, flag: str) -> np.ndarray:  # noqa: ANN401
    return np.append(np.flatnonzero(a.get_annotation(flag)), len(a))


def _min_over(a: Any, segments: np.ndarray, values: np.ndarray) -> np.ndarray:  # noqa: ANN401
    return spread_segment_wise(segments, apply_segment_wise(segments, values, np.min))


@_register_lazy_annotator("res_min_occupancy")
@_requires_annotations("is_res_start")
def res_min_occupancy(a: Any) -> np.ndarray:  # noqa: ANN401
    return _min_over(a, _segments(a, "is_res_start"), a.occupancy)


@_register_lazy_annotator("res_has_tip_atom")
@_requires_annotations("is_tip_atom", "is_res_start")
def res_has_tip_atom(a: Any) -> np.ndarray:  # noqa: ANN401
    seg = _segments(a, "is_res_start")
    return spread_segment_wise(seg, apply_segment_wise(seg, a.get_annotation("is_tip_atom"), np.any))


@_register_lazy_annotator("atomic_number")
def atomic_number(a: Any) -> np.ndarray:  # noqa: ANN401
    table = K.ELEMENT_NAME_TO_ATOMIC_NUMBER
    return np.array([table.get(e, K.UNKNOWN_ATOMIC_NUMBER) for e in np.char.upper(a.element)], dtype=np.int8)


@_register_lazy_annotator("is_token_start")
def is_token_start(a: Any) -> np.ndarray:  # noqa: ANN401
    out = np.zeros(len(a), bool)
    out[get_token_starts(a)] = True
    return out


@_register_lazy_annotator("token_id")
@_requires_annotations("is_token_start")
def token_id(a: Any) -> np.ndarray:  # noqa: ANN401
    starts = np.flatnonzero(a.get_annotation("is_token_start"))
    return spread_segment_wise(np.append(starts, len(a)), np.arange(len(starts)))


@_register_lazy_annotator("token_min_occupancy")
@_requires_annotations("is_token_start")
def token_min_occupancy(a: Any) -> np.ndarray:  # noqa: ANN401
    return _min_over(a, _segments(a, "is_token_start"), a.occupancy)


def _within_group_index(a: Any, group: str) -> np.ndarray:  # noqa: ANN401
    """Index of the residue within its group (chain), counted from 0 in order of appearance."""
    starts = a.get_residue_starts()
    groups = np.asarray(a.get_annotation(group))[starts]
    out = np.zeros(len(starts), np.int64)
    seen: dict[Any, int] = {}
    for i, g in enumerate(groups):
        out[i] = seen.get(g, 0)
        seen[g] = out[i] + 1
    return spread_segment_wise(np.append(starts, len(a)), out)


@_register_lazy_annotator("within_chain_res_idx")
def within_chain_res_idx(a: Any) -> np.ndarray:  # noqa: ANN401
    group = "chain_iid" if "chain_iid" in a.get_annotation_categories() else "chain_id"
    return _within_group_index(a, group)


# --- stereochemistry (per-CCD-code reference data, ``aw_stereo.bin`` + ``aw_stereo.idx``)
_STEREO_UNAVAILABLE = frozenset({"<A>", "<G>", "<M>"})  # placeholder codes with no CCD entry: skipped, as upstream does
_PLACEHOLDER = __import__("re").compile(r"\d+-\d+")  # an expandable-segment length range ("50-120"), also a one-atom placeholder


_NO_STEREO = {"chiral_centers": [], "double_bonds": []}


class _StereoTable:
    """Per-component stereo reference: an index (code, offset, length) and a memory-mapped blob, read per code on first use."""

    def __init__(self) -> None:
        import json  # noqa: PLC0415
        import mmap  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        here = Path(__file__).parent
        self.index = np.fromfile(here / "aw_stereo.idx", dtype=[("code", "S8"), ("off", "<u4"), ("len", "<u4")])
        with (here / "aw_stereo.bin").open("rb") as f:
            self.blob = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.unsupported = frozenset(json.loads((here / "aw_stereo_meta.json").read_text())["unsupported"])
        self.extra: dict[str, dict] = {}
        path = get_config().paths.stereo_extra
        if path:  # components the input file defines itself: their stereo reference, given by the user
            self.extra = json.loads(Path(path).read_text())
        self._json = json

    def get(self, code: str) -> dict | None:
        if code in self.extra:
            return self.extra[code]
        key = code.encode()
        i = int(np.searchsorted(self.index["code"], key))
        if i >= len(self.index) or self.index["code"][i] != key:
            return None
        off, n = int(self.index["off"][i]), int(self.index["len"][i])
        return self._json.loads(self.blob[off : off + n])


@functools.lru_cache(maxsize=1)
def _stereo_table() -> _StereoTable:
    return _StereoTable()


def _iter_residue_stereo(a: Any):  # noqa: ANN202, ANN401
    starts = a.get_residue_starts(add_exclusive_stop=True)
    table = _stereo_table()
    for start, stop in zip(starts[:-1], starts[1:], strict=True):
        res = str(a.res_name[start])
        if res == K.MASKED or res in _STEREO_UNAVAILABLE or _PLACEHOLDER.fullmatch(res):
            continue
        entry = table.get(res)
        if entry is None:
            from foldjet.structure.aw_ccd import CUSTOM, ccd_index  # noqa: PLC0415

            # a dictionary code without stereo centers has no entry; codes the reference could not perceive, and components
            # defined by the input file itself (their chirality needs RDKit), are named
            if res in table.unsupported or res in CUSTOM or res not in ccd_index():
                message = (f"no stereochemistry reference for residue {res!r}: it is not a dictionary component (or the reference could not perceive it) and "
                           "RDKit is not used here. Give the ligand a dictionary (CCD) code, or supply its reference in a JSON file named by FOLDJET_STEREO_EXTRA: "
                           f'{{"{res}": {{"chiral_centers": [{{"chiral_center_atom_name": "C1", "chiral_type": 1}}], "double_bonds": []}}}}; '
                           f'a ligand without stereocenters or stereo double bonds is {{"{res}": {{"chiral_centers": [], "double_bonds": []}}}}')
                raise NotImplementedError(message)
            entry = _NO_STEREO
        yield int(start), int(stop), entry


@_register_lazy_annotator("chiral_type")
def chiral_type(a: Any) -> np.ndarray:  # noqa: ANN401
    out = np.zeros(len(a), np.int8)
    for start, stop, stereo in _iter_residue_stereo(a):
        names = a.atom_name[start:stop]
        for center in stereo["chiral_centers"]:
            name = center.get("chiral_center_atom_name")
            if name is None:
                continue
            hit = np.flatnonzero(names == name)
            if len(hit):
                out[start + hit[0]] = int(center.get("chiral_type", 0))
    return out


@_register_lazy_annotator("stereogenic_bond_atoms")
def stereogenic_bond_atoms(a: Any) -> np.ndarray:  # noqa: ANN401
    mask = np.zeros(len(a), bool)
    if a.bonds is None:
        return mask
    for start, stop, stereo in _iter_residue_stereo(a):
        if not stereo["double_bonds"]:
            continue
        by_name = dict(zip(a.atom_name[start:stop], range(start, stop), strict=True))
        if len(by_name) != stop - start:
            message = "Double-bond stereo requires unique atom names within each residue"
            raise ValueError(message)
        for bond in stereo["double_bonds"]:
            names = bond["atom_names"][:2]
            if any(n not in by_name for n in names):
                continue
            left, right = (by_name[n] for n in names)
            neighbours, types = a.bonds.get_bonds(left)
            if np.any((neighbours == right) & (types == 2)):  # BondType.DOUBLE
                mask[[left, right]] = True
    return mask


@_register_lazy_annotator("chem_comp_type")
def chem_comp_type(a: Any) -> np.ndarray:  # noqa: ANN401
    """CCD component type of each atom's residue (``OTHER`` when the residue is not in the CCD)."""
    from foldjet.structure.aw_ccd import get_chem_comp_type  # noqa: PLC0415

    starts = a.get_residue_starts(add_exclusive_stop=True)
    sizes = np.diff(starts)
    types = np.empty(len(sizes), dtype=f"<U{K.MAX_CHEM_TYPE_LENGTH}")
    cache: dict[str, str] = {}
    for i, s in enumerate(starts[:-1]):
        name = str(a.res_name[s])
        if name not in cache:
            try:
                cache[name] = get_chem_comp_type(name)
            except KeyError:
                cache[name] = None
        types[i] = cache[name] if cache[name] is not None else _infer_type(set(a.atom_name[s : starts[i + 1]].tolist()))
    return np.repeat(types, sizes)


def _unimplemented(name: str) -> None:
    @_register_lazy_annotator(name)
    def gen(a: Any) -> np.ndarray:  # noqa: ANN401, ARG001
        message = f"annotation generator {name!r} has no native implementation yet"
        raise NotImplementedError(message)


for _n in ("is_carbohydrate",):
    _unimplemented(_n)


def _infer_type(names: set[str]) -> str:
    """Component type of a residue the CCD does not know, from its backbone atom names."""
    if {"N", "CA", "C"} <= names:
        return "L-PEPTIDE LINKING"
    if {"O3'", "P"} <= names:
        return "RNA LINKING" if "O2'" in names else "DNA LINKING"
    return "NON-POLYMER"


@_register_lazy_annotator("within_chain_source_res_idx")
def within_chain_source_res_idx(a: Any) -> np.ndarray:  # noqa: ANN401
    """``res_id`` counted from the first residue of each chain (keeps the gaps of the source numbering)."""
    from foldjet.structure.aw_expseg import (
        _within_group_source_res_idx,  # noqa: PLC0415
    )

    return _within_group_source_res_idx(a, "chain_iid" if "chain_iid" in a.get_annotation_categories() else "chain_id")
