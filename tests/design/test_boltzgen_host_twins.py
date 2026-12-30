"""The writers' host twins (``core.moved_with_twins`` / ``core.with_host_twins``): a device tensor the step left alone is
handed over as the host tensor it was moved from; one the step wrote, replaced or made stays on the device (and is copied)."""

from __future__ import annotations

import pytest
import torch

from foldjet.models.design.models.boltzgen import core

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"
)


def _upstream_move(module, batch, device, dataloader_idx=0):
    """``FromGeneratedDataModule.transfer_batch_to_device``: the dict's values replaced in place."""
    for key in batch:
        if key not in ("id", "path"):
            batch[key] = batch[key].to(device)
    return batch


def test_untouched_tensors_are_their_host_twins() -> None:
    core._TWINS.clear()
    host = {
        "read": torch.arange(6.0).reshape(2, 3),
        "written": torch.ones(3),
        "replaced": torch.zeros(2),
        "viewed": torch.arange(4),
        "id": ["design_0"],
    }
    batch = dict(host)
    with (
        torch.inference_mode()
    ):  # the predict loop pulls (and moves) a batch inside inference mode
        moved = core.moved_with_twins(
            _upstream_move, None, batch, torch.device("cuda"), 0
        )
        moved["written"].add_(1)
        moved["replaced"] = moved["replaced"] + 1
        moved["viewed"][:2].zero_()  # through a view: the base's counter moves too
        prediction = {"same": moved["read"], "made": moved["read"] * 2}
        handed_prediction = core.with_host_twins(prediction)
        handed_batch = core.with_host_twins(moved)
    assert handed_batch["read"] is host["read"]
    assert handed_prediction["same"] is host["read"]
    for key in ("written", "replaced", "viewed"):
        assert handed_batch[key].is_cuda, key
    assert handed_prediction["made"].is_cuda
    assert handed_batch["id"] == ["design_0"]
    torch.testing.assert_close(
        handed_batch["written"].cpu(), torch.full((3,), 2.0), rtol=0, atol=0
    )


def test_switched_off_keeps_every_tensor_on_the_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core._TWINS.clear()
    monkeypatch.setattr(core, "switched_off_twins", lambda: True)
    batch = {"read": torch.arange(3.0)}
    moved = core.moved_with_twins(_upstream_move, None, batch, torch.device("cuda"), 0)
    assert core.with_host_twins(moved)["read"].is_cuda
