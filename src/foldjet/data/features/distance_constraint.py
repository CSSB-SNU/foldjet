"""OpenDDE-v2's distance-constraint pair feature, resolved from a spec.

The trained constraint embedder reads a ``[tokens, tokens, 5]`` tensor on the
residue tokens of the trunk (``DenseSpec.distance_constraint_channels``):

| channel | meaning |
|---|---|
| 0 | a pair bound exists between the row token and the column token (1) |
| 1, 2 | that pair's lower / upper distance bound, divided by 32 A |
| 3 | the row token is a *source* of a site constraint on the column token (1) |
| 4 | that site's upper distance bound, divided by 32 A |

A ``pair`` entry bounds the distance between every token of ``left`` and every
token of ``right`` (symmetric); a ``site`` entry asks that every token of
``site`` lies within ``max_distance`` of its nearest ``source`` token. Distances
are measured between representative atoms (CA, C1' for nucleotides, every atom of
a ligand) and reach 32 A; the trained range of ``max_distance`` is 6-12 A. A
selector names a chain by its index in the spec (``chain_letters`` order, 0-based)
and optionally residue numbers (1-based within the chain); without ``positions``
it selects the whole chain.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from foldjet.data.inputs.spec import ConstraintSelector, DistanceConstraintSpec

#: Largest distance the feature represents; bounds are stored as a fraction of it.
MAX_DISTANCE = 32.0
CHANNELS = 5


class ConstraintError(ValueError):
    """A distance constraint that selects nothing, or cannot be represented."""


def _tokens(
    tensors: Mapping[str, Any],
    selectors: Sequence[ConstraintSelector],
    label: str,
) -> list[int]:
    """Token indices (into the bucketed example) the selectors name."""
    asym = tensors["asym_id"].cpu()
    residue = tensors["residue_index"].cpu()
    real = tensors["seq_mask"].cpu().bool()
    chosen = torch.zeros_like(real)
    for selector in selectors:
        mask = real & (asym == selector.chain + 1)
        if selector.positions is not None:
            mask &= torch.isin(
                residue, torch.tensor(selector.positions, dtype=residue.dtype)
            )
        if not bool(mask.any()):
            message = (
                f"{label}: {selector.model_dump(exclude_none=True)} selects no token"
            )
            raise ConstraintError(message)
        chosen |= mask
    return chosen.nonzero().flatten().tolist()


def _bound(value: float, label: str, *, allow_zero: bool) -> float:
    if not (value >= 0 if allow_zero else value > 0) or value > MAX_DISTANCE:
        interval = "[0" if allow_zero else "(0"
        message = f"{label} must lie in {interval}, {MAX_DISTANCE:g}] A, got {value}"
        raise ConstraintError(message)
    return float(value)


def _pairs(
    tensors: Mapping[str, Any],
    constraint: DistanceConstraintSpec,
    feature: torch.Tensor,
) -> None:
    """Channels 0-2: overlapping entries on one token pair intersect."""
    bounds: dict[tuple[int, int], tuple[float, float]] = {}
    for index, entry in enumerate(constraint.pair):
        label = f"distance_constraint.pair[{index}]"
        low = _bound(entry.min_distance, f"{label}.min_distance", allow_zero=True)
        high = _bound(entry.max_distance, f"{label}.max_distance", allow_zero=False)
        if low > high:
            message = f"{label}: min_distance {low} exceeds max_distance {high}"
            raise ConstraintError(message)
        left = _tokens(tensors, entry.left, f"{label}.left")
        right = _tokens(tensors, entry.right, f"{label}.right")
        for row in left:
            for column in right:
                if row == column:
                    message = f"{label}: token {row} is bounded against itself"
                    raise ConstraintError(message)
                for key in ((row, column), (column, row)):
                    old_low, old_high = bounds.get(key, (0.0, MAX_DISTANCE))
                    new = (max(old_low, low), min(old_high, high))
                    if new[0] > new[1]:
                        message = (
                            f"{label}: overlapping pair bounds on tokens {key} "
                            "have an empty intersection"
                        )
                        raise ConstraintError(message)
                    bounds[key] = new
    for (row, column), (low, high) in bounds.items():
        feature[row, column, 0] = 1.0
        feature[row, column, 1] = low / MAX_DISTANCE
        feature[row, column, 2] = high / MAX_DISTANCE


def _sites(
    tensors: Mapping[str, Any],
    constraint: DistanceConstraintSpec,
    feature: torch.Tensor,
) -> None:
    """Channels 3-4: one threshold per site token, sources and sites disjoint."""
    claimed: set[int] = set()
    for index, entry in enumerate(constraint.site):
        label = f"distance_constraint.site[{index}]"
        high = _bound(entry.max_distance, f"{label}.max_distance", allow_zero=False)
        source = _tokens(tensors, entry.source, f"{label}.source")
        site = _tokens(tensors, entry.site, f"{label}.site")
        if overlap := sorted(set(source) & set(site)):
            message = f"{label}: source and site must be disjoint (tokens {overlap})"
            raise ConstraintError(message)
        if repeated := sorted(claimed & set(site)):
            message = (
                f"{label}: tokens {repeated} already belong to one site constraint"
            )
            raise ConstraintError(message)
        claimed.update(site)
        rows = torch.tensor(source).unsqueeze(1)
        columns = torch.tensor(site).unsqueeze(0)
        feature[rows, columns, 3] = 1.0
        feature[rows, columns, 4] = high / MAX_DISTANCE


def build(
    tensors: Mapping[str, Any], constraint: DistanceConstraintSpec
) -> torch.Tensor:
    """Resolve ``constraint`` on ``tensors``' tokens: ``[N, N, 5]`` float32, CPU.

    ``N`` is the bucketed token count (padding tokens are never selected).
    """
    count = int(tensors["asym_id"].shape[-1])
    feature = torch.zeros(count, count, CHANNELS)
    _pairs(tensors, constraint, feature)
    _sites(tensors, constraint, feature)
    return feature
