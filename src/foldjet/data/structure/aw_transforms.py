"""The transform-pipeline base (``Transform`` / ``Compose`` / ``TransformedDict``) and the small helpers RFD4's pipeline calls.

Written from the behaviour the RFD4 pipeline relies on: a transform checks the history of earlier transforms and its
input, runs ``forward`` on a dict that carries its history, and a ``Compose`` runs transforms in order and names the
stage that failed.  Random-state capture for error messages is not kept.
"""

from __future__ import annotations

import re
import time

_REGEX_CACHE: dict[str, re.Pattern[str]] = {}
from abc import ABC, abstractmethod
from collections.abc import Iterable
from enum import IntEnum
from typing import Any, ClassVar

import numpy as np


class TransformPipelineError(Exception):
    """A transform rejected its input."""


class TransformedDict(dict):
    """A dict that carries ``__transform_history__``."""

    def __new__(cls, existing: dict | None = None, **kwargs: Any) -> TransformedDict:
        if isinstance(existing, TransformedDict):
            return existing
        obj = super().__new__(cls)
        obj.update(existing if existing is not None else kwargs)
        obj.__transform_history__ = []
        return obj


class Transform(ABC):
    validate_input: bool = True
    raise_if_invalid_input: bool = True
    requires_previous_transforms: ClassVar[list] = []
    incompatible_previous_transforms: ClassVar[list] = []
    previous_transforms_order_matters: bool = False
    _track_transform_history: bool = True

    def check_input(self, data: dict) -> None:
        return None

    @abstractmethod
    def forward(self, data: dict, *args: Any, **kwargs: Any) -> dict: ...

    @staticmethod
    def _name(t: Any) -> str:
        return (
            t
            if isinstance(t, str)
            else (t.__name__ if isinstance(t, type) else type(t).__name__)
        )

    def _check_history(self, data: TransformedDict) -> None:
        incompat = self.incompatible_previous_transforms
        reqs = self.requires_previous_transforms
        if not incompat and not reqs:
            return
        history = [r["name"] for r in data.__transform_history__]
        for t in incompat:
            name = self._name(t)
            if name in history:
                message = f"Transform `{type(self).__name__}` cannot be applied after {name}; history: {history}"
                raise ValueError(message)
        if not reqs:
            return
        indices = []
        for t in reqs:
            name = self._name(t)
            pat = _REGEX_CACHE.get(name)
            if pat is None:
                pat = re.compile(name)
                _REGEX_CACHE[name] = pat
            hits = [i for i, h in enumerate(history) if pat.search(h)]
            if len(hits) != 1:
                message = f"Transform `{name}` must appear exactly once in the transform history {history}, found {len(hits)}."
                raise ValueError(message)
            indices.append(hits[0])
        if self.previous_transforms_order_matters and indices != sorted(indices):
            message = (
                f"Transform `{type(self).__name__}` requires {reqs} in this order."
            )
            raise ValueError(message)

    def __call__(self, data: dict, *args: Any, **kwargs: Any) -> dict:
        if not isinstance(data, TransformedDict):
            data = TransformedDict(data)
        if self.validate_input:
            try:
                self._check_history(data)
                self.check_input(data)
            except Exception as e:
                text = f"Invalid input for {type(self).__name__}: {e}"
                if self.raise_if_invalid_input:
                    raise TransformPipelineError(text) from e
                return data
        track = self._track_transform_history
        if track:
            inst = id(self)
            rec = {
                "name": type(self).__name__,
                "instance": inst,
                "start_time": time.time(),
                "end_time": None,
                "processing_time": None,
            }
            data.__transform_history__ = [*data.__transform_history__, rec]
        history = data.__transform_history__
        data = self.forward(data, *args, **kwargs)
        if not isinstance(data, dict):
            message = f"`forward` method of {type(self).__name__} must return a dictionary, not {type(data)}."
            raise AssertionError(message)
        if not isinstance(data, TransformedDict):
            data = TransformedDict(data)
            if not data.__transform_history__:
                data.__transform_history__ = history
        if track:
            rec["end_time"] = time.time()
            rec["processing_time"] = rec["end_time"] - rec["start_time"]
        return data

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def __add__(self, other: Any) -> Compose:
        if isinstance(other, Compose):
            return Compose([self, *other.transforms])
        if isinstance(other, Transform):
            return Compose([self, other])
        if isinstance(other, list):
            return Compose([self, *other])
        message = f"Expected a Transform or list of Transforms or Compose, but got a {type(other)}"
        raise ValueError(message)


class Compose(Transform):
    _track_transform_history = False

    def __init__(
        self,
        transforms: list[Transform],
        track_rng_state: bool = True,
        print_rng_state: bool = False,
    ) -> None:
        if not isinstance(transforms, (list, tuple)) or not transforms:
            message = "Expected a non-empty list or tuple of Transforms"
            raise ValueError(message)
        bad = [t for t in transforms if not isinstance(t, Transform)]
        if bad:
            message = (
                f"Expected a list or tuple of Transforms, but got a {type(bad[0])}"
            )
            raise ValueError(message)
        self.transforms = transforms
        self.track_rng_state = track_rng_state
        self.print_rng_state = print_rng_state
        self.latest_rng_state_dict = None

    def forward(
        self, data: dict, rng_state_dict: Any = None, _stop_before: Any = None
    ) -> dict:
        del rng_state_dict
        transform = None
        try:
            for idx, transform in enumerate(self.transforms):
                if _stop_before is not None and (
                    (isinstance(_stop_before, int) and idx == _stop_before)
                    or (
                        isinstance(_stop_before, str)
                        and type(transform).__name__ == _stop_before
                    )
                    or (
                        isinstance(_stop_before, Transform)
                        and type(transform) is type(_stop_before)
                    )
                ):
                    break
                data = transform(data)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            msg = f"Transforms failed at stage `{type(transform).__name__}`: {e}"
            if "example_id" in data:
                msg += f"\nFailure occurred for example ID: {data['example_id']}."
            e.args = (msg,)
            raise
        return data

    def __add__(self, other: Any) -> Compose:
        if isinstance(other, Compose):
            return Compose(
                self.transforms + other.transforms,
                self.track_rng_state or other.track_rng_state,
            )
        if isinstance(other, Transform):
            return Compose([*self.transforms, other], self.track_rng_state)
        if isinstance(other, list):
            return Compose(self.transforms + other, self.track_rng_state)
        message = f"Expected a Transform or list of Transforms or Compose, but got a {type(other)}"
        raise ValueError(message)

    def __repr__(self) -> str:
        return (
            "Compose(\n  "
            + ",\n  ".join(type(t).__name__ for t in self.transforms)
            + "\n)"
        )

    def __len__(self) -> int:
        return len(self.transforms)

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, slice):
            return Compose(self.transforms[idx], self.track_rng_state)
        if isinstance(idx, Iterable):
            return Compose([self.transforms[i] for i in idx], self.track_rng_state)
        return self.transforms[idx]


_TORCH_DTYPES = (
    np.float64,
    np.float32,
    np.float16,
    np.complex64,
    np.complex128,
    np.int64,
    np.int32,
    np.int16,
    np.int8,
    np.uint64,
    np.uint32,
    np.uint16,
    np.uint8,
    np.bool_,
)


def convert_to_torch(data: dict, keys: list[str], device: str = "cpu") -> dict:
    """Numpy arrays under ``keys`` (also inside dicts and lists) become tensors on ``device``."""
    import torch

    def conv(v: Any) -> Any:
        if isinstance(v, np.ndarray) and v.dtype in _TORCH_DTYPES:
            return torch.tensor(v, device=device)
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        if isinstance(v, list):
            return [conv(x) for x in v]
        return v

    for key in keys:
        if key not in data:
            message = f"Key '{key}' not found in the data dictionary."
            raise KeyError(message)
        data[key] = conv(data[key])
    return data


# --- input checks
def check_atom_array_annotation(
    data: dict, required: list[str], forbidden: list[str] = (), n_body: int = 1
) -> None:
    from foldjet.data.structure.aw_providers import _categories

    have = set(_categories(data["atom_array"], n_body))
    if not set(required) <= have:
        message = f"Key `atom_array` is missing the following annotations: {set(required) - have}"
        raise ValueError(message)
    if len(forbidden) > 0 and set(forbidden) <= have:
        message = (
            f"Key `atom_array` has the following forbidden annotations: {forbidden}"
        )
        raise ValueError(message)


def check_contains_keys(data: dict, keys: list[str]) -> None:
    for key in keys:
        if key not in data:
            message = f"Key `{key}` not in data. Available keys: {list(data.keys())}"
            raise KeyError(message)


def check_is_instance(data: dict, key: str, expected_type: type) -> None:
    if not isinstance(data[key], expected_type):
        message = f"Key `{key}` in data is not of type `{expected_type}`, got {type(data[key])}"
        raise ValueError(message)


def check_nonzero_length(data: dict, key: str) -> None:
    if len(data[key]) == 0:
        message = f"Key {key} in data has length 0"
        raise ValueError(message)


def check_atom_array_has_bonds(data: dict) -> None:
    if data["atom_array"].bonds is None:
        message = "Key `atom_array` in data has no `bonds` defined."
        raise ValueError(message)


# --- random rigid motions
def get_random_rots(batch_size: int, mode: str = "torch", device: Any = None) -> Any:
    """Uniform random rotations: QR of a Gaussian matrix with the signs fixed (proper rotations)."""
    if mode == "numpy":
        q, r = np.linalg.qr(
            np.random.standard_normal((batch_size, 3, 3)).astype(np.float32)
        )
        q = (
            q
            * np.where(np.diagonal(r, axis1=-2, axis2=-1) < 0, -1.0, 1.0)[
                :, np.newaxis, :
            ]
        )
        q[:, :, -1] *= np.where(np.linalg.det(q) < 0, -1.0, 1.0)[:, np.newaxis]
        return q
    if mode == "torch":
        import torch

        q, r = torch.linalg.qr(torch.randn(batch_size, 3, 3, device=device))
        q *= torch.where(torch.diagonal(r, dim1=-2, dim2=-1) < 0, -1.0, 1.0).unsqueeze(
            -2
        )
        q[:, :, -1] *= torch.where(torch.det(q) < 0, -1.0, 1.0).unsqueeze(-1)
        return q
    message = f"Invalid mode {mode}, expected 'torch' or 'numpy'"
    raise ValueError(message)


def random_rigid_augmentation(
    coord_atom_lvl: Any, batch_size: int, s: float = 1.0
) -> Any:
    """``batch_size`` random rotations (+ translations of scale ``s``) applied to ``[B, L, 3]`` coordinates."""
    import torch

    rots = get_random_rots(batch_size, device=coord_atom_lvl.device)
    trans = s * torch.randn(batch_size, 3, device=coord_atom_lvl.device)
    if batch_size == 1:
        rots, trans = rots.squeeze(0), trans.squeeze(0)
        rots, trans = rots.unsqueeze(0), trans.unsqueeze(0)
    return torch.einsum("bij,blj->bli", rots, coord_atom_lvl) + trans.unsqueeze(1)


class SSEnum(IntEnum):
    """Secondary-structure groups of a residue."""

    NONE = 0
    HELIX = 1
    SHEET = 2
    LOOP = 3
    NON_PROTEIN = 4

    @classmethod
    def names(cls) -> list[str]:
        return ["none", "helix", "sheet", "loop", "non_protein"]

    @classmethod
    def to_string(cls, value: int) -> str:
        return cls.names()[int(value)]


class RealizeExpandableSegments(Transform):
    """Draw the length of each expandable segment and replace the sentinel by that many masked residues."""

    incompatible_previous_transforms: ClassVar[list] = [
        "UnindexFlaggedTokens",
        "RemoveUnresolvedPNUnits",
        "CropContiguousLikeAF3",
        "CropSpatialLikeAF3",
        "LoadPolymerMSAs",
        "PairAndMergePolymerMSAs",
        "SampleDesignTask",
        "FeaturizeMSALikeAF3",
    ]

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        self._rng = rng

    def check_input(self, data: dict) -> None:
        if "atom_array" not in data:
            message = (
                "RealizeExpandableSegments requires 'atom_array' key in data dict."
            )
            raise ValueError(message)

    def forward(self, data: dict) -> dict:
        from foldjet.data.structure.aw_expseg import (
            realize_expandable_segments,
        )

        data["atom_array"] = realize_expandable_segments(
            data["atom_array"], rng=self._rng
        )
        return data


class ListBuilder:
    """Builds a list with ``+=``."""

    def __init__(self) -> None:
        self.list: list = []

    def __add__(self, other: Any) -> ListBuilder:
        if isinstance(other, list):
            self.list.extend(other)
        elif isinstance(other, ListBuilder):
            self.list.extend(other.list)
        else:
            self.list.append(other)
        return self

    def tolist(self) -> list:
        return self.list


# --- generic transforms
class AddData(Transform):
    def __init__(self, data: dict, allow_overwrite: bool = False) -> None:
        self.data = data
        self.validate_input = not allow_overwrite

    def check_input(self, data: dict) -> None:
        clash = [k for k in self.data if k in data]
        if clash:
            message = f"Keys already in data: {clash}"
            raise KeyError(message)

    def forward(self, data: dict) -> dict:
        data.update(self.data)
        return data


class RemoveKeys(Transform):
    def __init__(self, keys: list[str], require_keys_exist: bool = True) -> None:
        self.keys = keys
        self.validate_input = require_keys_exist

    def check_input(self, data: dict) -> None:
        check_contains_keys(data, self.keys)

    def forward(self, data: dict) -> dict:
        for key in self.keys:
            data.pop(key, None)
        return data


class SubsetToKeys(Transform):
    def __init__(self, keys: list[str], require_keys_exist: bool = True) -> None:
        self.keys = keys
        self.validate_input = require_keys_exist

    def forward(self, data: dict) -> dict:
        return {k: data[k] for k in self.keys if k in data}


class Identity(Transform):
    def forward(self, data: dict) -> dict:
        return data


class RaiseError(Transform):
    def __init__(
        self,
        error_type: Any = ValueError,
        error_message: str = "User requested raising an error.",
    ) -> None:
        self.error_type, self.error_message = error_type, error_message

    def forward(self, data: dict) -> dict:
        raise self.error_type(self.error_message)


class RaiseOnCondition(Transform):
    def __init__(
        self, condition: Any, error_message: str, exception_to_raise: type = ValueError
    ) -> None:
        self.condition, self.error_message, self.exception_class = (
            condition,
            error_message,
            exception_to_raise,
        )

    def forward(self, data: dict) -> dict:
        if self.condition(data):
            raise self.exception_class(self.error_message)
        return data


class ApplyFunction(Transform):
    def __init__(self, func: Any) -> None:
        self.func = func

    def forward(self, data: dict) -> dict:
        return self.func(data)


class ConditionalRoute(Transform):
    def __init__(self, condition_func: Any, transform_map: dict) -> None:
        self.condition_func, self.transform_map = condition_func, transform_map

    def forward(self, data: dict) -> dict:
        return self.transform_map.get(self.condition_func(data), Identity())(data)


class RandomRoute(Transform):
    validate_input = False
    raise_if_invalid_input = False

    def __init__(self, transforms: list[Transform], probs: list[float]) -> None:
        if len(transforms) != len(probs):
            message = f"Number of transforms must match number of probabilities. Got {len(transforms)} and {len(probs)}."
            raise AssertionError(message)
        total = float(np.sum(probs))
        if not (np.isclose(total, 1) or np.isclose(total, 0)):
            message = f"Probabilities must sum to 1 or 0. Got {total}"
            raise AssertionError(message)
        self.transforms, self.probs = transforms, probs

    @classmethod
    def from_dict(cls, d: dict) -> RandomRoute:
        return cls(list(d.keys()), list(d.values()))

    @classmethod
    def from_list(cls, pairs: list) -> RandomRoute:
        probs, transforms = zip(*pairs, strict=False)
        return cls(list(transforms), list(probs))

    def forward(self, data: dict) -> dict:
        if np.isclose(np.sum(self.probs), 0):
            return data
        return self.transforms[np.random.choice(len(self.transforms), p=self.probs)](
            data
        )


class ConvertToTorch(Transform):
    def __init__(self, keys: list[str], device: str = "cpu") -> None:
        self.keys, self.device = keys, device

    def check_input(self, data: dict) -> None:
        check_contains_keys(data, self.keys)

    def forward(self, data: dict) -> dict:
        return convert_to_torch(data, self.keys, self.device)


# --- atom-array transforms
class AddGlobalAtomIdAnnotation(Transform):
    def __init__(self, allow_overwrite: bool = False) -> None:
        self.allow_overwrite = allow_overwrite

    def check_input(self, data: dict) -> None:
        if (
            "atom_id" in data["atom_array"].get_annotation_categories()
            and not self.allow_overwrite
        ):
            message = "AtomArray already contains 'atom_id' annotation! It would be overwritten."
            raise ValueError(message)

    def forward(self, data: dict) -> dict:
        from foldjet.data.structure.aw_funcs import (
            add_global_atom_id_annotation,
        )

        data["atom_array"] = add_global_atom_id_annotation(data["atom_array"])
        return data


class AddGlobalTokenIdAnnotation(Transform):
    def __init__(self, allow_overwrite: bool = False) -> None:
        self.allow_overwrite = allow_overwrite

    def check_input(self, data: dict) -> None:
        if (
            "token_id" in data["atom_array"].get_annotation_categories()
            and not self.allow_overwrite
        ):
            message = "AtomArray already contains 'token_id' annotation! It would be overwritten."
            raise ValueError(message)

    def forward(self, data: dict) -> dict:
        from foldjet.data.structure.aw_funcs import (
            add_global_token_id_annotation,
        )

        data["atom_array"] = add_global_token_id_annotation(data["atom_array"])
        return data


class AddWithinPolyResIdxAnnotation(Transform):
    incompatible_previous_transforms: ClassVar[list] = [
        "CropContiguousLikeAF3",
        "CropSpatialLikeAF3",
    ]

    def check_input(self, data: dict) -> None:
        check_atom_array_annotation(data, ["chain_iid", "is_polymer"])

    def forward(self, data: dict) -> dict:
        from foldjet.data.structure.aw_expseg import _within_poly_res_idx

        data["atom_array"].set_annotation(
            "within_poly_res_idx", _within_poly_res_idx(data["atom_array"])
        )
        return data


class CopyAnnotation(Transform):
    def __init__(self, annotation_to_copy: str, new_annotation: str) -> None:
        self.annotation_to_copy, self.new_annotation = (
            annotation_to_copy,
            new_annotation,
        )

    def check_input(self, data: dict) -> None:
        from foldjet.data.structure.plus import has_annotation

        if self.annotation_to_copy != "coord" and not has_annotation(
            data["atom_array"], self.annotation_to_copy
        ):
            message = (
                f"Annotation {self.annotation_to_copy} does not exist in the AtomArray."
            )
            raise AssertionError(message)
        if has_annotation(data["atom_array"], self.new_annotation):
            message = (
                f"Annotation {self.new_annotation} already exists in the AtomArray."
            )
            raise AssertionError(message)

    def forward(self, data: dict) -> dict:
        a = data["atom_array"]
        a.set_annotation(
            self.new_annotation,
            a.coord.copy()
            if self.annotation_to_copy == "coord"
            else a.get_annotation(self.annotation_to_copy).copy(),
        )
        return data


class ApplyFunctionToAtomArray(Transform):
    def __init__(self, func: Any) -> None:
        self.func = func

    def check_input(self, data: dict) -> None:
        from foldjet.data.structure.atomarray import AtomArray

        check_contains_keys(data, ["atom_array"])
        check_is_instance(data, "atom_array", AtomArray)

    def forward(self, data: dict) -> dict:
        data["atom_array"] = self.func(data["atom_array"])
        return data


class RemoveHydrogens(Transform):
    def __init__(self, hydrogen_names: tuple | list = ("1", "H", "D", "T")) -> None:
        self.hydrogen_names = hydrogen_names

    def check_input(self, data: dict) -> None:
        check_contains_keys(data, ["atom_array"])

    def forward(self, data: dict) -> dict:
        a = data["atom_array"]
        data["atom_array"] = a[~np.isin(a.element, list(self.hydrogen_names))]
        return data


class RemoveTerminalOxygen(Transform):
    def check_input(self, data: dict) -> None:
        check_atom_array_annotation(data, ["atom_name", "chain_type"])

    def forward(self, data: dict) -> dict:
        from foldjet.data.structure.aw_funcs import (
            remove_protein_terminal_oxygen,
        )

        data["atom_array"] = remove_protein_terminal_oxygen(data["atom_array"])
        return data


class RemoveNucleicAcidTerminalOxygen(Transform):
    def check_input(self, data: dict) -> None:
        check_atom_array_annotation(data, ["atom_name", "chain_type"])

    def forward(self, data: dict) -> dict:
        from foldjet.data.structure.aw_funcs import (
            remove_nucleic_acid_terminal_oxygen,
        )

        data["atom_array"] = remove_nucleic_acid_terminal_oxygen(data["atom_array"])
        return data


class AtomizeByCCDName(Transform):
    incompatible_previous_transforms: ClassVar[list] = [
        "AddTokenBondAdjacency",
        "AddRF2AAChiralFeatures",
        "AddGlobalTokenIdAnnotation",
        "AtomizeByCCDName",
        "EncodeAtomArray",
    ]

    def __init__(
        self,
        atomize_by_default: bool,
        res_names_to_atomize: list[str] | None = None,
        res_names_to_ignore: list[str] | None = None,
        move_atomized_part_to_end: bool = False,
        validate_atomize: bool = False,
    ) -> None:
        self.res_names_to_atomize = (
            np.asarray(res_names_to_atomize)
            if res_names_to_atomize is not None
            else np.array([])
        )
        self.res_names_to_ignore = (
            np.asarray(res_names_to_ignore)
            if res_names_to_ignore is not None
            else np.array([])
        )
        if np.any(np.isin(self.res_names_to_ignore, self.res_names_to_atomize)):
            message = (
                "Cannot atomize and ignore the same residue name at the same time."
            )
            raise ValueError(message)
        if validate_atomize or move_atomized_part_to_end:
            from foldjet.data.structure.aw_compat import StubError

            message = "AtomizeByCCDName: validate_atomize / move_atomized_part_to_end have no native implementation"
            raise StubError(message)
        self.atomize_by_default = atomize_by_default

    def check_input(self, data: dict) -> None:
        check_contains_keys(data, ["atom_array"])
        check_nonzero_length(data, "atom_array")

    def forward(self, data: dict) -> dict:
        a = data["atom_array"]
        atomize = np.full(len(a), self.atomize_by_default, bool)
        if len(self.res_names_to_ignore):
            atomize[np.isin(a.res_name, self.res_names_to_ignore)] = False
        if len(self.res_names_to_atomize):
            atomize[np.isin(a.res_name, self.res_names_to_atomize)] = True
        if "atomize" in a.get_annotation_categories():
            atomize |= a.atomize
        a.set_annotation("atomize", atomize)
        return data


class AnnotateCovalentModifications(Transform):
    incompatible_previous_transforms: ClassVar[list] = [
        "AtomizeByCCDName",
        "AddGlobalTokenIdAnnotation",
    ]

    def __init__(
        self,
        reassign_modified_residue: bool = True,
        atomize_modified_residue: bool = True,
    ) -> None:
        self.reassign_modified_residue, self.atomize_modified_residue = (
            reassign_modified_residue,
            atomize_modified_residue,
        )

    def check_input(self, data: dict) -> None:
        check_contains_keys(data, ["atom_array"])
        check_atom_array_annotation(data, ["pn_unit_id", "pn_unit_iid"])

    def forward(self, data: dict) -> dict:
        a = data["atom_array"]
        b = a.bonds.as_array()
        b = b[a.pn_unit_iid[b[:, 0]] != a.pn_unit_iid[b[:, 1]]] if len(b) else b
        b = b[a.is_polymer[b[:, 0]] != a.is_polymer[b[:, 1]]] if len(b) else b
        cats = a.get_annotation_categories()
        if "atomize" not in cats:
            a.set_annotation("atomize", np.zeros(len(a), bool))
        if "is_covalent_modification" not in cats:
            a.set_annotation("is_covalent_modification", np.zeros(len(a), bool))
        starts = a.get_residue_starts()
        res_of = np.searchsorted(starts, np.arange(len(a)), side="right") - 1
        for i, j, _ in b.tolist():
            poly, non = (i, j) if a.is_polymer[i] else (j, i)
            mask = res_of == res_of[poly]
            if self.reassign_modified_residue:
                a.pn_unit_id[mask] = a.pn_unit_id[non]
                a.pn_unit_iid[mask] = a.pn_unit_iid[non]
            if self.atomize_modified_residue:
                a.atomize[mask] = True
            a.is_covalent_modification[a.pn_unit_iid == a.pn_unit_iid[non]] = True
        return data
