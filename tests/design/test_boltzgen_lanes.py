"""BoltzGen Infer stage pipeline: how the lanes split a command (host only)."""

from __future__ import annotations

import pytest

from foldjet.design.boltzgen import lanes


def _base(count: int, items: int, chunk: int = 10) -> lanes.Lane:
    return lanes.Lane(0, count, chunk, 1, items, 0, 0, lanes.LANE_STEPS, output="out")


def test_design_index_is_the_number_a_stem_ends_in():
    assert lanes.design_index("1g13prot_7") == 7
    assert lanes.design_index("a_b_12") == 12
    assert lanes.design_index("nodigits") is None
    assert lanes.design_index("x_y") is None


@pytest.mark.parametrize(("count", "items"), [(2, 1), (3, 1), (2, 2), (3, 2), (4, 3), (2, 5)])
def test_every_design_belongs_to_exactly_one_lane(count: int, items: int):
    base = _base(count, items)
    taken: list[int] = []
    for index in range(count):
        lane = lanes.lane_of(base, index)
        taken += list(range(lane.first, lane.last))
    assert sorted(taken) == list(range(items * base.chunk))


def test_one_design_batch_is_designed_by_lane_zero_only():
    base = _base(3, 1)
    assert [(lanes.lane_of(base, i).lo, lanes.lane_of(base, i).hi) for i in range(3)] == [(0, 1), (0, 0), (0, 0)]


def test_as_many_batches_as_lanes_are_one_batch_a_lane():
    base = _base(2, 2)
    assert [(lanes.lane_of(base, i).lo, lanes.lane_of(base, i).hi) for i in range(2)] == [(0, 1), (1, 2)]




def test_positions_are_the_design_numbers_in_a_lane(monkeypatch: pytest.MonkeyPatch):
    items = [{"id": ["1g13prot_5"]}, {"id": "1g13prot_7"}]
    assert lanes.positions(items, 100) == [100, 101]  # not a lane: base + k
    monkeypatch.setattr(lanes, "STATE", _base(2, 1))
    assert lanes.positions(items, 100) == [5, 7]


def test_a_writer_fallback_gets_host_tensors_back():
    import torch

    from foldjet.design.boltzgen import core

    value = {"coords": torch.arange(6.0).reshape(2, 3), "rest": [torch.ones(2), 3, "id"]}
    wrapped = core._wrap_arrays(value)  # noqa: SLF001
    assert isinstance(wrapped["coords"], core._Array)  # noqa: SLF001
    back = core._unwrap_arrays(wrapped)  # noqa: SLF001
    assert torch.equal(back["coords"], value["coords"])
    assert torch.equal(back["rest"][0], value["rest"][0])
    assert back["rest"][1:] == [3, "id"]
