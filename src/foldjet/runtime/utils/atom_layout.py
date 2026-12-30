"""Moving per-atom tensors between atom layouts with precomputed gather tables.

A layout is an arrangement of atoms along one or more tensor axes: dense
``[tokens, 24]``, flat query blocks ``[subsets, 32]``, key windows
``[subsets, 128]`` and so on. A ``GatherInfo`` says, for every slot of the
target layout, which slot of the (flattened) source layout fills it and whether
the slot is real; ``convert`` applies it to a tensor.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch

from foldjet.runtime.utils import gather_grad


def _shape_tuple(value: Any) -> tuple[int, ...]:
    if isinstance(value, torch.Tensor):
        value = value.cpu().tolist()
    return tuple(int(v) for v in value)


@dataclasses.dataclass(frozen=True)
class GatherInfo:
    """Gather table from a source layout to a target layout.

    ``gather_idxs`` (int) and ``gather_mask`` (bool) have the target layout's
    shape; each index points into the source layout flattened to one axis, and
    the mask zeroes padding slots. ``input_shape`` is the source layout's shape.
    """

    gather_idxs: torch.Tensor
    gather_mask: torch.Tensor
    input_shape: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_shape", _shape_tuple(self.input_shape))
        if self.gather_idxs.shape != self.gather_mask.shape:
            raise ValueError(
                f"gather_idxs {tuple(self.gather_idxs.shape)} and gather_mask "
                f"{tuple(self.gather_mask.shape)} must have one shape"
            )

    def __getitem__(self, key: Any) -> GatherInfo:
        return GatherInfo(
            self.gather_idxs[key], self.gather_mask[key], self.input_shape
        )

    @property
    def shape(self) -> tuple[int, ...]:
        """The target layout's shape."""
        return tuple(self.gather_idxs.shape)

    @staticmethod
    def _keys(prefix: str | None) -> tuple[str, str, str]:
        head = f"{prefix}:" if prefix else ""
        return (f"{head}gather_idxs", f"{head}gather_mask", f"{head}input_shape")

    def as_dict(self, key_prefix: str | None = None) -> dict[str, torch.Tensor]:
        """Flat entries ``<prefix>:gather_idxs`` / ``:gather_mask`` / ``:input_shape``."""
        idx_key, mask_key, shape_key = self._keys(key_prefix)
        return {
            idx_key: self.gather_idxs,
            mask_key: self.gather_mask,
            shape_key: torch.tensor(self.input_shape, dtype=torch.int64),
        }

    @classmethod
    def from_dict(
        cls, d: dict[str, torch.Tensor], key_prefix: str | None = None
    ) -> GatherInfo:
        """Inverse of ``as_dict``; the source shape becomes static Python ints."""
        idx_key, mask_key, shape_key = cls._keys(key_prefix)
        return cls(d[idx_key], d[mask_key], _shape_tuple(d[shape_key]))


def convert(
    gather_info: GatherInfo,
    arr: torch.Tensor,
    *,
    layout_axes: tuple[int, ...] = (0,),
) -> torch.Tensor:
    """Re-lay ``arr`` from ``gather_info``'s source layout into its target layout.

    ``layout_axes`` are the consecutive axes of ``arr`` that hold the source layout;
    axes before them are batch axes and axes after them are feature axes, both kept.
    The first layout axis may be longer than the source layout's (padding rows are
    never indexed); the others must match. Padding slots of the target are zero.
    """
    rank = arr.ndim
    axes = tuple(a % rank for a in layout_axes)
    first, stop = axes[0], axes[-1] + 1
    if axes != tuple(range(first, stop)):
        raise ValueError(f"layout_axes must be consecutive, got {layout_axes}")

    src_shape = tuple(arr.shape[first:stop])
    want = gather_info.input_shape
    if (
        len(src_shape) != len(want)
        or src_shape[0] < want[0]
        or src_shape[1:] != want[1:]
    ):
        raise ValueError(
            f"array of shape {tuple(arr.shape)} with layout axes {layout_axes} is "
            f"incompatible with the source layout {want}: the first layout axis may be longer, the "
            "others must be equal"
        )

    lead, trail = arr.shape[:first], arr.shape[stop:]
    flat = arr.reshape(*lead, math.prod(src_shape), *trail)
    idx = gather_info.gather_idxs
    if first <= 4 and gather_grad.applies(flat, idx, first):
        # Same gather; a backward that avoids torch's serialised scatter onto
        # the padding targets, bitwise equal (utils/gather_grad.py).
        out = gather_grad.IndexGather.apply(flat, idx, first)
    elif first <= 4:
        out = flat[(slice(None),) * first + (idx,)]
    else:
        raise ValueError("at most 4 batch axes are supported")

    keep = gather_info.gather_mask.reshape(
        (1,) * len(lead) + tuple(idx.shape) + (1,) * len(trail)
    )
    out *= keep
    return out
