"""Third unification pass: the helpers that replaced per-model copies behave as the copies did."""

from __future__ import annotations

import io
import json
from pathlib import Path

import torch

from foldjet.models.design.generation.sequence_base import run_record
from foldjet.models.design.shared import loading


def test_read_state_maps_a_zip_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "w.pt"
    torch.save({"a": torch.arange(4.0)}, path)
    state = loading.read_state(path)
    assert torch.equal(state["a"], torch.arange(4.0))


def test_read_state_falls_back_for_a_legacy_file(tmp_path: Path) -> None:
    path = tmp_path / "legacy.pt"
    torch.save({"a": torch.ones(3)}, path, _use_new_zipfile_serialization=False)
    assert torch.equal(loading.read_state(path)["a"], torch.ones(3))


def test_mmap_torch_load_tries_mmap_and_restores(tmp_path: Path) -> None:
    path = tmp_path / "w.pt"
    torch.save({"a": torch.ones(2)}, path)
    original = torch.load
    with loading.mmap_torch_load():
        assert torch.load is not original
        assert torch.equal(torch.load(path, weights_only=True)["a"], torch.ones(2))
        buffer = io.BytesIO()
        torch.save({"b": torch.zeros(1)}, buffer)
        buffer.seek(0)
        assert "b" in torch.load(buffer, weights_only=True)  # not a path: untouched
    assert torch.load is original


def test_init_draws_is_the_one_list() -> None:
    from foldjet.models.design.models.rfd4 import core

    assert core.DRAWS is loading.INIT_DRAWS
    assert set(loading.INIT_DRAWS) <= set(loading._RANDOM_INITIALISERS)
    assert all(hasattr(torch.nn.init, name) for name in loading.INIT_DRAWS)


class _Sink:
    def __init__(self, name: str) -> None:
        self.name = name


def test_run_record_keeps_the_key_order_of_the_old_literals() -> None:
    file = _Sink("summary.tsv")
    out = Path("/x/out")
    caliby = run_record(
        model="caliby",
        backend="b",
        backbones=3,
        done=2,
        failed=1,
        skipped=0,
        out_dir=out,
        summary=file,
        wall=1.23456,
        loaded=0.5,
        settings={"k": 1},
        middle={"sequences_per_backbone": 2, "temperature": 0.1, "sweeps": 5},
    )
    old = {
        "model": "caliby",
        "backend": "b",
        "backbones": 3,
        "done": 2,
        "failed": 1,
        "skipped": 0,
        "sequences_per_backbone": 2,
        "temperature": 0.1,
        "sweeps": 5,
        "out_dir": "/x/out",
        "summary": "summary.tsv",
        "seconds": 1.235,
        "model_load_seconds": 0.5,
        "seconds_per_backbone": round(1.23456 / 3, 4),
        "mpnn_settings": {"k": 1},
    }
    assert json.dumps(caliby) == json.dumps(old)
    score = run_record(
        model="M",
        backend="b",
        backbones=2,
        done=0,
        failed=0,
        skipped=2,
        out_dir=out,
        summary=file,
        wall=2.0,
        loaded=1.0,
        settings=None,
        tail={"timing": {"t": 1}},
    )
    assert list(score) == [
        "model",
        "backend",
        "backbones",
        "done",
        "failed",
        "skipped",
        "out_dir",
        "summary",
        "seconds",
        "model_load_seconds",
        "seconds_per_backbone",
        "timing",
    ]
    assert score["seconds_per_backbone"] == 2.0
