"""PXDesign training: schedule, entry parsing, task dict, EMA (CPU, no upstream package needed)."""

import pytest
import torch

from foldjet.design import pxdesign_data, pxdesign_train


def test_lr_schedule_is_protenix_af3():
    cfg = pxdesign_train.TrainConfig(lr=1.0, warmup_steps=10, decay_every=100, decay_factor=0.5)
    assert pxdesign_train.lr_at(5, cfg) == pytest.approx(0.5)
    assert pxdesign_train.lr_at(10, cfg) == pytest.approx(1.0)
    assert pxdesign_train.lr_at(150, cfg) == pytest.approx(0.5)


def test_parse_entry():
    assert pxdesign_data.parse_entry("A:B") == ("A", "B", None)
    assert pxdesign_data.parse_entry("A:B:1-116") == ("A", "B", "1-116")
    with pytest.raises(ValueError, match="TARGET:BINDER"):
        pxdesign_data.parse_entry("A")


def test_task_dict(tmp_path):
    task = pxdesign_data.task_dict("t", tmp_path / "x.cif", "A", 80, crop="1-116", hotspots=(40, 99))
    assert task["binder_length"] == 80
    assert task["target"]["chains"]["A"] == {"crop": ["1-116"], "hotspots": [40, 99]}


def test_ema_lerp():
    p = torch.nn.Parameter(torch.zeros(3))
    ema = pxdesign_train.Ema([p], 0.9)
    with torch.no_grad():
        p.fill_(1.0)
    ema.update()
    assert torch.allclose(ema.shadow[0], torch.full((3,), 0.1))
