"""Atom layouts: named atoms in a fixed array shape, and gathers between layouts.

An ``AtomLayout`` holds six same-shaped arrays (atom name, element, residue name,
residue id, chain id, chain type); an empty atom name marks a padding slot. A
``GatherInfo`` maps one layout onto another by the (chain id, residue id, atom name)
of every atom.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

_FIELDS = ("atom_name", "atom_element", "res_name", "res_id", "chain_id", "chain_type")


@dataclasses.dataclass(frozen=True)
class AtomLayout:
    """Atoms in a fixed shape, e.g. ``[num_atoms]`` or ``[num_tokens, per_token]``."""

    atom_name: np.ndarray
    res_id: np.ndarray
    chain_id: np.ndarray
    atom_element: np.ndarray | None = None
    res_name: np.ndarray | None = None
    chain_type: np.ndarray | None = None

    def __post_init__(self) -> None:
        shape = self.atom_name.shape
        for name in _FIELDS:
            value = getattr(self, name)
            if value is not None and value.shape != shape:
                message = (
                    f"All arrays must have the shape {shape}; {name} has {value.shape}"
                )
                raise ValueError(message)
        if self.atom_name.dtype != object:
            message = (
                "atom_name must have dtype object (its truth value is the atom mask)"
            )
            raise ValueError(message)

    def __getitem__(self, key: Any) -> AtomLayout:
        return AtomLayout(
            atom_name=self.atom_name[key],
            res_id=self.res_id[key],
            chain_id=self.chain_id[key],
            atom_element=None if self.atom_element is None else self.atom_element[key],
            res_name=None if self.res_name is None else self.res_name[key],
            chain_type=None if self.chain_type is None else self.chain_type[key],
        )

    @property
    def shape(self) -> tuple[int, ...]:
        """The layout shape."""
        return self.atom_name.shape

    def copy_and_pad_to(self, shape: tuple[int, ...]) -> AtomLayout:
        """Return a copy padded at the end of every axis to ``shape``."""
        if len(shape) != self.atom_name.ndim:
            message = (
                f"Incompatible shape {shape}. Current layout has shape {self.shape}."
            )
            raise ValueError(message)
        if any(new < old for old, new in zip(self.shape, shape, strict=True)):
            message = f"Can't pad {self.shape} to the smaller shape {shape}."
            raise ValueError(message)
        width = [(0, new - old) for old, new in zip(self.shape, shape, strict=True)]
        blank = np.array("", dtype=object)

        def pad(value: np.ndarray | None) -> np.ndarray | None:
            return (
                None if value is None else np.pad(value, width, constant_values=blank)
            )

        return AtomLayout(
            atom_name=pad(self.atom_name),  # pyright: ignore[reportArgumentType]
            res_id=np.pad(self.res_id, width, constant_values=0),
            chain_id=pad(self.chain_id),  # pyright: ignore[reportArgumentType]
            atom_element=pad(self.atom_element),
            res_name=pad(self.res_name),
            chain_type=pad(self.chain_type),
        )

    def to_array(self) -> np.ndarray:
        """Return the six fields stacked: shape ``(6, *shape)``, dtype object."""
        if (
            self.atom_element is None
            or self.res_name is None
            or self.chain_type is None
        ):
            message = "All optional fields need to be present."
            raise ValueError(message)
        return np.stack([getattr(self, name) for name in _FIELDS_IN_ORDER], axis=0)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> AtomLayout:
        """Invert ``to_array``."""
        if arr.shape[0] != len(_FIELDS_IN_ORDER):
            message = f"Expected shape (6, ...), got {arr.shape}"
            raise ValueError(message)
        return cls(**dict(zip(_FIELDS_IN_ORDER, arr, strict=True)))


# the dataclass field order, which ``to_array`` stacks in
_FIELDS_IN_ORDER = (
    "atom_name",
    "res_id",
    "chain_id",
    "atom_element",
    "res_name",
    "chain_type",
)


def empty_bonds() -> AtomLayout:
    """Return an empty ``(0, 2)`` bond layout."""
    return AtomLayout(
        atom_name=np.empty((0, 2), dtype=object),
        res_id=np.empty((0, 2), dtype=int),
        res_name=np.empty((0, 2), dtype=object),
        chain_id=np.empty((0, 2), dtype=object),
        chain_type=np.empty((0, 2), dtype=object),
        atom_element=np.empty((0, 2), dtype=object),
    )


@dataclasses.dataclass(frozen=True)
class GatherInfo:
    """Gather indices into a flattened source array, a mask, and the source shape."""

    gather_idxs: np.ndarray
    gather_mask: np.ndarray
    input_shape: np.ndarray

    def __post_init__(self) -> None:
        if self.gather_mask.shape != self.gather_idxs.shape:
            message = (
                f"gather_idxs {self.gather_idxs.shape} and gather_mask"
                f" {self.gather_mask.shape} differ"
            )
            raise ValueError(message)

    def __getitem__(self, key: Any) -> GatherInfo:
        return GatherInfo(
            self.gather_idxs[key], self.gather_mask[key], self.input_shape
        )

    @property
    def shape(self) -> tuple[int, ...]:
        """The output shape."""
        return self.gather_idxs.shape

    def as_dict(self, key_prefix: str | None = None) -> dict[str, np.ndarray]:
        """Return the three arrays under ``<prefix>:gather_idxs`` etc."""
        prefix = f"{key_prefix}:" if key_prefix else ""
        return {
            prefix + "gather_idxs": self.gather_idxs,
            prefix + "gather_mask": self.gather_mask,
            prefix + "input_shape": self.input_shape,
        }


def compute_gather_idxs(
    *, source_layout: AtomLayout, target_layout: AtomLayout, fill_value: int = 0
) -> GatherInfo:
    """Return where each target atom sits in the flat source (chain, res id, name)."""
    index = {
        uid: i
        for i, uid in enumerate(
            zip(
                source_layout.chain_id.ravel(),
                source_layout.res_id.ravel(),
                source_layout.atom_name.ravel(),
                strict=True,
            )
        )
    }
    idxs, mask = [], []
    for uid in zip(
        target_layout.chain_id.ravel(),
        target_layout.res_id.ravel(),
        target_layout.atom_name.ravel(),
        strict=True,
    ):
        found = index.get(uid)
        idxs.append(fill_value if found is None else found)
        mask.append(found is not None)
    shape = target_layout.atom_name.shape
    return GatherInfo(
        gather_idxs=np.array(idxs, dtype=int).reshape(shape),
        gather_mask=np.array(mask, dtype=bool).reshape(shape),
        input_shape=np.array(source_layout.atom_name.shape),
    )


def convert(
    gather_info: GatherInfo, arr: np.ndarray, *, layout_axes: tuple[int, ...] = (0,)
) -> np.ndarray:
    """Return ``arr`` moved from the source to the target layout; unmapped slots 0."""
    axes = tuple(i if i >= 0 else i + arr.ndim for i in layout_axes)
    begin, end = axes[0], axes[-1] + 1
    if axes != tuple(range(begin, end)):
        message = f"layout_axes must be continuous. Got {layout_axes}."
        raise ValueError(message)
    layout_shape = arr.shape[begin:end]
    expected = gather_info.input_shape
    if len(layout_shape) != expected.size or (
        layout_shape[0] < expected[0]
        or np.any(np.array(layout_shape[1:]) != expected[1:])
    ):
        message = (
            f"Layout axes {layout_axes} of an array {arr.shape} do not fit the"
            f" gather input {expected}."
        )
        raise ValueError(message)
    batch, features = arr.shape[:begin], arr.shape[end:]
    flat = arr.reshape((*batch, int(np.prod(layout_shape)), *features))
    out = flat[(slice(None),) * begin + (gather_info.gather_idxs,)]
    out *= gather_info.gather_mask.reshape(
        (1,) * len(batch) + gather_info.gather_mask.shape + (1,) * len(features)
    )
    return out


def fill_in_optional_fields(
    minimal: AtomLayout, reference_atoms: AtomLayout
) -> AtomLayout:
    """Return ``minimal`` with element, res name and chain type from a reference."""
    if len(reference_atoms.shape) > 1:
        message = "Only flat layouts are supported as reference."
        raise ValueError(message)
    gather = compute_gather_idxs(source_layout=reference_atoms, target_layout=minimal)
    missing = minimal.atom_name.astype(bool) & ~gather.gather_mask
    if np.any(missing):
        message = (
            f"{int(np.sum(missing))} missing atoms in reference: {minimal[missing]}"
        )
        raise ValueError(message)

    def take(values: np.ndarray | None) -> np.ndarray:
        out = values[gather.gather_idxs]  # pyright: ignore[reportOptionalSubscript]
        out[~gather.gather_mask] = ""
        return out

    return dataclasses.replace(
        minimal,
        atom_element=take(reference_atoms.atom_element),
        res_name=take(reference_atoms.res_name),
        chain_type=take(reference_atoms.chain_type),
    )


def wrap(value: Any) -> np.ndarray:
    """Return ``value`` as a 0-d object array (numpy never iterates into it)."""
    out = np.empty((), dtype=object)
    out[()] = value
    return out


def unwrap(value: Any) -> Any:
    """Return the object a 0-d object array holds, anything else unchanged."""
    if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype == object:
        return value.item()
    return value
