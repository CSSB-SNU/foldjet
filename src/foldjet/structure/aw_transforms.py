"""The transform-pipeline base (``Transform`` / ``Compose`` / ``TransformedDict``) and the small helpers RFD4's pipeline calls.

Written from the behaviour the RFD4 pipeline relies on: a transform checks the history of earlier transforms and its
input, runs ``forward`` on a dict that carries its history, and a ``Compose`` runs transforms in order and names the
stage that failed.  Random-state capture for error messages is not kept.
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from enum import IntEnum
from typing import Any, ClassVar

import numpy as np


class TransformPipelineError(Exception):
    """A transform rejected its input."""


class TransformedDict(dict):
    """A dict that carries ``__transform_history__``."""

    def __new__(cls, existing: dict | None = None, **kwargs: Any) -> TransformedDict:  # noqa: ANN401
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
    def forward(self, data: dict, *args: Any, **kwargs: Any) -> dict:  # noqa: ANN401
        ...

    @staticmethod
    def _name(t: Any) -> str:  # noqa: ANN401
        return t if isinstance(t, str) else (t.__name__ if isinstance(t, type) else type(t).__name__)

    def _check_history(self, data: TransformedDict) -> None:
        history = [r["name"] for r in data.__transform_history__]
        for t in self.incompatible_previous_transforms:
            if self._name(t) in history:
                message = f"Transform `{type(self).__name__}` cannot be applied after {self._name(t)}; history: {history}"
                raise ValueError(message)
        indices = []
        for t in self.requires_previous_transforms:
            hits = [i for i, h in enumerate(history) if re.compile(self._name(t)).search(h)]
            if len(hits) != 1:
                message = f"Transform `{self._name(t)}` must appear exactly once in the transform history {history}, found {len(hits)}."
                raise ValueError(message)
            indices.append(hits[0])
        if self.previous_transforms_order_matters and indices != sorted(indices):
            message = f"Transform `{type(self).__name__}` requires {self.requires_previous_transforms} in this order."
            raise ValueError(message)

    def __call__(self, data: dict, *args: Any, **kwargs: Any) -> dict:  # noqa: ANN401
        data = TransformedDict(data)
        if self.validate_input:
            try:
                self._check_history(data)
                self.check_input(data)
            except Exception as e:  # noqa: BLE001
                text = f"Invalid input for {type(self).__name__}: {e}"
                if self.raise_if_invalid_input:
                    raise TransformPipelineError(text) from e
                return data
        if self._track_transform_history:
            data.__transform_history__ = [*data.__transform_history__, {"name": type(self).__name__, "instance": hex(id(self)),
                                                                        "start_time": time.time(), "end_time": None, "processing_time": None}]
        history = data.__transform_history__
        data = self.forward(data, *args, **kwargs)
        if not isinstance(data, dict):
            message = f"`forward` method of {type(self).__name__} must return a dictionary, not {type(data)}."
            raise AssertionError(message)
        data = TransformedDict(data)
        if not getattr(data, "__transform_history__", None):
            data.__transform_history__ = history
        if self._track_transform_history:
            for rec in reversed(data.__transform_history__):
                if rec["instance"] == hex(id(self)):
                    rec["end_time"] = time.time()
                    rec["processing_time"] = rec["end_time"] - rec["start_time"]
        return data

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def __add__(self, other: Any) -> Compose:  # noqa: ANN401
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

    def __init__(self, transforms: list[Transform], track_rng_state: bool = True, print_rng_state: bool = False) -> None:  # noqa: FBT001, FBT002
        if not isinstance(transforms, (list, tuple)) or not transforms:
            message = "Expected a non-empty list or tuple of Transforms"
            raise ValueError(message)
        bad = [t for t in transforms if not isinstance(t, Transform)]
        if bad:
            message = f"Expected a list or tuple of Transforms, but got a {type(bad[0])}"
            raise ValueError(message)
        self.transforms = transforms
        self.track_rng_state = track_rng_state
        self.print_rng_state = print_rng_state
        self.latest_rng_state_dict = None

    def forward(self, data: dict, rng_state_dict: Any = None, _stop_before: Any = None) -> dict:  # noqa: ANN401
        del rng_state_dict
        transform = None
        try:
            for idx, transform in enumerate(self.transforms):
                if _stop_before is not None and (
                    (isinstance(_stop_before, int) and idx == _stop_before)
                    or (isinstance(_stop_before, str) and type(transform).__name__ == _stop_before)
                    or (isinstance(_stop_before, Transform) and type(transform) is type(_stop_before))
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

    def __add__(self, other: Any) -> Compose:  # noqa: ANN401
        if isinstance(other, Compose):
            return Compose(self.transforms + other.transforms, self.track_rng_state or other.track_rng_state)
        if isinstance(other, Transform):
            return Compose([*self.transforms, other], self.track_rng_state)
        if isinstance(other, list):
            return Compose(self.transforms + other, self.track_rng_state)
        message = f"Expected a Transform or list of Transforms or Compose, but got a {type(other)}"
        raise ValueError(message)

    def __repr__(self) -> str:
        return "Compose(\n  " + ",\n  ".join(type(t).__name__ for t in self.transforms) + "\n)"

    def __len__(self) -> int:
        return len(self.transforms)

    def __getitem__(self, idx: Any) -> Any:  # noqa: ANN401
        if isinstance(idx, slice):
            return Compose(self.transforms[idx], self.track_rng_state)
        if isinstance(idx, Iterable):
            return Compose([self.transforms[i] for i in idx], self.track_rng_state)
        return self.transforms[idx]


_TORCH_DTYPES = (np.float64, np.float32, np.float16, np.complex64, np.complex128, np.int64, np.int32, np.int16, np.int8,
                 np.uint64, np.uint32, np.uint16, np.uint8, np.bool_)


def convert_to_torch(data: dict, keys: list[str], device: str = "cpu") -> dict:
    """Numpy arrays under ``keys`` (also inside dicts and lists) become tensors on ``device``."""
    import torch  # noqa: PLC0415

    def conv(v: Any) -> Any:  # noqa: ANN401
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
def check_atom_array_annotation(data: dict, required: list[str], forbidden: list[str] = (), n_body: int = 1) -> None:  # noqa: B006
    from foldjet.structure.aw_providers import _categories  # noqa: PLC0415

    have = set(_categories(data["atom_array"], n_body))
    if not set(required) <= have:
        message = f"Key `atom_array` is missing the following annotations: {set(required) - have}"
        raise ValueError(message)
    if len(forbidden) > 0 and set(forbidden) <= have:
        message = f"Key `atom_array` has the following forbidden annotations: {forbidden}"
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
def get_random_rots(batch_size: int, mode: str = "torch", device: Any = None) -> Any:  # noqa: ANN401
    """Uniform random rotations: QR of a Gaussian matrix with the signs fixed (proper rotations)."""
    if mode == "numpy":
        q, r = np.linalg.qr(np.random.standard_normal((batch_size, 3, 3)).astype(np.float32))
        q = q * np.where(np.diagonal(r, axis1=-2, axis2=-1) < 0, -1.0, 1.0)[:, np.newaxis, :]
        q[:, :, -1] *= np.where(np.linalg.det(q) < 0, -1.0, 1.0)[:, np.newaxis]
        return q
    if mode == "torch":
        import torch  # noqa: PLC0415

        q, r = torch.linalg.qr(torch.randn(batch_size, 3, 3, device=device))
        q *= torch.where(torch.diagonal(r, dim1=-2, dim2=-1) < 0, -1.0, 1.0).unsqueeze(-2)
        q[:, :, -1] *= torch.where(torch.det(q) < 0, -1.0, 1.0).unsqueeze(-1)
        return q
    message = f"Invalid mode {mode}, expected 'torch' or 'numpy'"
    raise ValueError(message)


def random_rigid_augmentation(coord_atom_lvl: Any, batch_size: int, s: float = 1.0) -> Any:  # noqa: ANN401
    """``batch_size`` random rotations (+ translations of scale ``s``) applied to ``[B, L, 3]`` coordinates."""
    import torch  # noqa: PLC0415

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
