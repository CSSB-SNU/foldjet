"""Small tensor helpers shared by the dense modules."""

from collections.abc import Iterable

import torch


def _reduced_axes(dim: int | Iterable[int] | None, rank: int) -> tuple[int, ...]:
    if dim is None:
        return tuple(range(rank))
    if isinstance(dim, int):
        return (dim,)
    if isinstance(dim, Iterable):
        return tuple(int(d) for d in dim)
    raise TypeError("dim must be an int, an iterable of ints or None")


def mask_mean(
    mask: torch.Tensor,
    value: torch.Tensor,
    dim: int | Iterable[int] | None = None,
    keepdim: bool = False,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Mean of ``value`` over ``dim`` counting only entries where ``mask`` is set.

    ``mask`` has the rank of ``value``; along a reduced axis it either matches
    ``value`` or has size 1, in which case it stands for every entry of that axis
    (the denominator is scaled by the axis length). The denominator is clamped to
    ``eps``.
    """
    if mask.ndim != value.ndim:
        raise ValueError(f"mask rank {mask.ndim} != value rank {value.ndim}")
    axes = _reduced_axes(dim, value.ndim)
    scale = 1.0
    for axis in axes:
        m, v = mask.shape[axis], value.shape[axis]
        if m == 1:
            scale *= v
        elif m != v:
            raise ValueError(
                f"mask {tuple(mask.shape)} does not fit value {tuple(value.shape)}"
            )
    numerator = (mask * value).sum(dim=axes, keepdim=keepdim)
    count = mask.sum(dim=axes, keepdim=keepdim) * scale
    return numerator / count.clamp(min=eps)
