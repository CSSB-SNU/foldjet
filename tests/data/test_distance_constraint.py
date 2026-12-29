"""OpenDDE-v2's distance constraint: the spec field and the pair tensor it makes."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from pydantic import ValidationError

from foldjet.data.features import distance_constraint as dc
from foldjet.data.inputs.spec import DistanceConstraintSpec, InferenceSpec

# chain 0: 4 residues, chain 1: 3 residues, two padding tokens
TENSORS = {
    "asym_id": torch.tensor([1, 1, 1, 1, 2, 2, 2, 0, 0]),
    "residue_index": torch.tensor([1, 2, 3, 4, 1, 2, 3, 0, 0]),
    "seq_mask": torch.tensor([1, 1, 1, 1, 1, 1, 1, 0, 0]),
}


def _sel(chain: int, *positions: int) -> dict[str, Any]:
    return {"chain": chain, **({"positions": list(positions)} if positions else {})}


def _pair(left: Any, right: Any, high: float, low: float = 0.0) -> dict[str, Any]:
    return {
        "left": [left],
        "right": [right],
        "min_distance": low,
        "max_distance": high,
    }


def _site(source: Any, site: Any, high: float) -> dict[str, Any]:
    return {"source": [source], "site": [site], "max_distance": high}


def _spec(**entries: list[dict[str, Any]]) -> DistanceConstraintSpec:
    return DistanceConstraintSpec.model_validate(entries)


def test_pair_bounds_are_symmetric_and_normalised_by_32_angstrom():
    spec = _spec(pair=[_pair(_sel(0, 2), _sel(1, 3), 16, low=3)])
    feature = dc.build(TENSORS, spec)
    assert feature.shape == (9, 9, 5)
    for row, column in ((1, 6), (6, 1)):
        assert feature[row, column].tolist() == [1.0, 3 / 32, 0.5, 0.0, 0.0]
    assert feature[:, :, 0].sum() == 2
    assert feature[:, :, 3:].abs().sum() == 0


def test_site_constraint_marks_source_rows_with_one_shared_threshold():
    spec = _spec(site=[_site(_sel(1), _sel(0, 2, 3), 8)])
    feature = dc.build(TENSORS, spec)
    assert feature[:, :, 3].nonzero().tolist() == [
        [row, column] for row in (4, 5, 6) for column in (1, 2)
    ]
    assert torch.all(feature[4:7, 1:3, 4] == 0.25)
    assert feature[:, :, :3].abs().sum() == 0


def test_overlapping_pair_bounds_intersect():
    spec = _spec(
        pair=[
            _pair(_sel(0, 1), _sel(1, 1), 12, low=2),
            _pair(_sel(0, 1), _sel(1), 10, low=4),
        ]
    )
    feature = dc.build(TENSORS, spec)
    assert feature[0, 4, 1:3].tolist() == [4 / 32, 10 / 32]
    assert feature[0, 5, 1:3].tolist() == [4 / 32, 10 / 32]


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ({"pair": [_pair(_sel(0, 9), _sel(1), 8)]}, "selects no token"),
        ({"pair": [_pair(_sel(0), _sel(1), 40)]}, "max_distance"),
        ({"pair": [_pair(_sel(0), _sel(1), 8, low=9)]}, "exceeds"),
        ({"pair": [_pair(_sel(0), _sel(0), 8)]}, "itself"),
        ({"site": [_site(_sel(0), _sel(0, 1), 8)]}, "disjoint"),
        (
            {"site": [_site(_sel(1), _sel(0, 1), 8), _site(_sel(1), _sel(0, 1, 2), 9)]},
            "already belong",
        ),
    ],
)
def test_builder_refuses_what_the_model_cannot_represent(
    entries: dict[str, list[dict[str, Any]]], message: str
):
    with pytest.raises(dc.ConstraintError, match=message):
        dc.build(TENSORS, _spec(**entries))


def test_padding_tokens_are_never_selected():
    feature = dc.build(TENSORS, _spec(site=[_site(_sel(1), _sel(0), 8)]))
    assert feature[7:].abs().sum() == 0
    assert feature[:, 7:].abs().sum() == 0


def test_spec_field_rejects_empty_and_unknown_chains():
    base = {
        "chain_letters": {"0": "A", "1": "B"},
        "fasta": {"A": "a.fasta", "B": "b.fasta"},
    }
    with pytest.raises(ValidationError, match="at least one"):
        InferenceSpec.model_validate({**base, "distance_constraint": {}})
    with pytest.raises(ValidationError, match="chain index 2"):
        InferenceSpec.model_validate(
            {
                **base,
                "distance_constraint": {"site": [_site(_sel(2), _sel(0), 8)]},
            }
        )
    ok = InferenceSpec.model_validate(
        {**base, "distance_constraint": {"pair": [_pair(_sel(0), _sel(1), 8)]}}
    )
    assert ok.distance_constraint is not None
