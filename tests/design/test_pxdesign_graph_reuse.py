"""PXDesign: the step graph served over several seeds, and the deferred files of a seed (CPU)."""

from __future__ import annotations

import pytest
import torch

from foldjet.models.design.models.pxdesign import core


def _inputs(seed: int) -> tuple:
    generator = torch.Generator().manual_seed(seed)
    features = {
        "ref_pos": torch.randn(5, 3, generator=generator),
        "n": 5,
        "name": "x",
        "nested": [torch.randn(2, generator=generator), None],
    }
    trunk = torch.randn(1, 4, generator=generator).expand(
        3, 4
    )  # one row broadcast over three samples
    return features, trunk


def test_static_copy_keeps_the_broadcast_and_owns_its_storage() -> None:
    features, trunk = _inputs(0)
    copy_features, copy_trunk = core._static_copy(features), core._static_copy(trunk)
    assert copy_trunk.stride(0) == 0
    assert copy_trunk.untyped_storage().data_ptr() != trunk.untyped_storage().data_ptr()
    assert torch.equal(copy_trunk, trunk)
    assert torch.equal(copy_features["ref_pos"], features["ref_pos"])
    assert (
        copy_features["ref_pos"].untyped_storage().data_ptr()
        != features["ref_pos"].untyped_storage().data_ptr()
    )


def test_refill_writes_in_place_and_keeps_the_addresses() -> None:
    static = core._static_copy(_inputs(0))
    pointers = (static[0]["ref_pos"].data_ptr(), static[1].data_ptr())
    live = _inputs(1)
    assert core._structure_ok(static, live)
    assert core._refill_from(static, live)
    assert torch.equal(static[0]["ref_pos"], live[0]["ref_pos"])
    assert torch.equal(static[1], live[1])
    assert pointers == (static[0]["ref_pos"].data_ptr(), static[1].data_ptr())


def test_a_different_structure_is_not_refilled() -> None:
    static = core._static_copy(_inputs(0))
    features, trunk = _inputs(1)
    for other in (
        (features, trunk[:, :2]),  # a shape
        (features, trunk.to(torch.float16)),  # a dtype
        ({**features, "n": 6}, trunk),  # a plain value
        ({**features, "name": "y"}, trunk),
        ({k: v for k, v in features.items() if k != "name"}, trunk),  # a key
        (features, torch.randn(3, 4)),  # the broadcast is a written tensor now
    ):
        assert not core._structure_ok(static, other)


def test_unsupported_leaves_make_the_graph_not_reusable() -> None:
    with pytest.raises(NotImplementedError):
        core._static_copy({"a": object()})


def test_settle_writes_each_marker_after_its_files() -> None:
    order: list[str] = []

    class Held:
        def __init__(self, name: str) -> None:
            self.name = name
            self.marks = [
                (
                    lambda owner, directory, name=name: order.append(
                        f"mark {name} {directory}"
                    ),
                    None,
                    f"d_{name}",
                )
            ]

        def finish(self) -> None:
            order.append(f"files {self.name}")

    core._DEFERRED.extend([Held("a"), Held("b")])
    core.settle_writers()
    assert order == ["files a", "mark a d_a", "files b", "mark b d_b"]
    assert not core._DEFERRED
    core.settle_writers()  # nothing deferred: a no-op
    assert len(order) == 4


def test_a_failed_writer_leaves_no_marker() -> None:
    order: list[str] = []

    class Held:
        marks = [(lambda owner, directory: order.append("mark"), None, "d")]

        def finish(self) -> None:
            msg = "a structure writer failed"
            raise RuntimeError(msg)

    core._DEFERRED[:] = [Held()]
    with pytest.raises(RuntimeError):
        core.settle_writers()
    assert order == []
    core._DEFERRED.clear()
