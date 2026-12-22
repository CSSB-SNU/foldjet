"""Shared training pieces: --set, log rows, checkpoints, the loop, graphs."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING

import pytest
import torch

from foldjet.design.training import checkpoint, config, logs, loop

if TYPE_CHECKING:
    from pathlib import Path


@dataclasses.dataclass
class Cfg:
    out: str = ""
    lr: float = 1e-3
    batch: int = 4
    flag: bool = False
    name: str = "a"
    betas: tuple[float, float] = (0.9, 0.99)
    steps: int = 6
    log_every: int = 2


def test_set_values_take_the_type_of_the_default() -> None:
    cfg = config.apply_overrides(
        Cfg(),
        ["lr=5e-4", "batch=8", "flag=yes", "name=xyz", "betas=[0.8, 0.9]"],
        reserved={"out"},
    )
    assert (cfg.lr, cfg.batch, cfg.flag, cfg.name, cfg.betas) == (
        5e-4,
        8,
        True,
        "xyz",
        (0.8, 0.9),
    )
    assert config.parse_value(default=True, raw="false") is False


def test_set_refuses_unknown_and_reserved_names() -> None:
    with pytest.raises(ValueError, match="not a training hyper-parameter"):
        config.apply_overrides(Cfg(), ["nope=1"])
    with pytest.raises(ValueError, match="out=x"):
        config.apply_overrides(Cfg(), ["out=x"], reserved={"out"})


def test_row_format_and_finite_check() -> None:
    assert (
        logs.format_row({"step": 3, "loss": 0.123456789, "name": "x"})
        == "step=3 loss=0.12346 name=x"
    )
    logs.require_finite(1, 1.0)
    with pytest.raises(FloatingPointError):
        logs.require_finite(2, float("nan"))


def test_summary_is_one_json_line_and_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    logs.dump_summary({"a": 1}, tmp_path / "s.json", tag="T")
    assert capsys.readouterr().out == 'T {"a": 1}\n'
    assert json.loads((tmp_path / "s.json").read_text()) == {"a": 1}


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    model = torch.nn.Linear(3, 2)
    checkpoint.save(tmp_path / "last.pt", model, 7, Cfg(), ema={"w": torch.ones(1)})
    other = torch.nn.Linear(3, 2)
    assert checkpoint.resume(tmp_path / "none.pt", other) is None
    assert checkpoint.resume(tmp_path / "last.pt", other, enabled=False) is None
    state = checkpoint.resume(tmp_path / "last.pt", other)
    assert state["step"] == 7
    assert list(state) == ["model", "ema", "step", "config"]
    assert torch.equal(other.weight, model.weight)


class Toy(loop.Trainer):
    """A trainer with nothing but the hooks: sums its batches."""

    def __init__(self, cfg: Cfg, out: Path) -> None:
        self.config, self.out, self.graphs = cfg, out, None
        self.model = torch.nn.Linear(1, 1)
        self.prepare_run()
        self.total, self.captured_with = 0.0, "unset"

    def build_loader(self, step0: int):
        return loop.make_loader(list(range(step0, 100)), workers=0, prefetch=2)

    def precapture(self, first) -> None:
        self.captured_with = first

    def continues(self, step: int) -> bool:
        return step < self.config.steps

    def step(self, batch, step: int) -> None:
        self.total += float(batch)

    def log_due(self, step: int) -> bool:
        return step % self.config.log_every == 0

    def row(self, step: int, steps: int, timing: dict[str, float]) -> dict:
        return {"step": step, "loss": self.total / steps, **timing}

    def save(self, path: Path, step: int) -> None:
        checkpoint.save(path, self.model, step, self.config)


def test_loop_logs_windows_and_resumes(tmp_path: Path) -> None:
    trainer = Toy(Cfg(), tmp_path)
    step, history = trainer.fit(0)
    assert step == 6
    assert (
        trainer.captured_with == 0
    )  # precapture got the first batch, which the first step then used
    assert [r["step"] for r in history] == [2, 4, 6]
    assert list(history[0]) == ["step", "loss", "ms_per_step", "data_wait_fraction"]
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 3
    assert json.loads((tmp_path / "config.json").read_text())["steps"] == 6
    trainer.save(tmp_path / "last.pt", step)
    again = Toy(Cfg(steps=8), tmp_path)
    assert again.resume(enabled=True)[0] == 6
    assert again.fit(6)[0] == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
def test_graph_cache_captures_once_and_replays() -> None:
    from foldjet.design.training.graphs import GraphCache

    x = torch.zeros(4, device="cuda")
    cache = GraphCache()
    warmed: list[int] = []
    out = cache.capture(
        "k", lambda: x.add_(1).clone(), lambda: warmed.append(1), warm=2
    )
    assert "k" in cache
    assert len(cache) == 1
    assert len(warmed) == 2
    assert out is cache.replay("k")
    assert (
        float(x[0]) == 1.0
    )  # capture and warm-up do not touch x; the one replay adds 1
    assert cache.capture_seconds > 0


def test_deterministic_run_follows_the_config_switch(monkeypatch) -> None:
    import types

    from foldjet import config
    from foldjet.design.training import runtime

    before = torch.are_deterministic_algorithms_enabled()
    for flag in (False, True):
        monkeypatch.setattr(
            config,
            "get_config",
            lambda flag=flag: types.SimpleNamespace(
                runtime=types.SimpleNamespace(deterministic=flag)
            ),
        )
        monkeypatch.setattr(runtime, "get_config", config.get_config)
        with runtime.deterministic_run():
            assert torch.are_deterministic_algorithms_enabled() == (before or flag)
            assert torch.is_deterministic_algorithms_warn_only_enabled() or not flag
        assert torch.are_deterministic_algorithms_enabled() == before


def test_ema_lerp_and_tensor_weight_updates() -> None:
    from foldjet.design.training.optim import Ema

    p = torch.nn.Parameter(torch.zeros(3))
    lerp, ramp = Ema([p], 0.9), Ema([p])
    with torch.no_grad():
        p.fill_(1.0)
    lerp.update()
    ramp.update(torch.tensor(0.25))
    assert torch.allclose(lerp.shadow[0], torch.full((3,), 0.1))
    assert torch.allclose(ramp.shadow[0], torch.full((3,), 0.25))


def test_checkpoint_load_reads_the_model_of_a_saved_state(tmp_path: Path) -> None:
    source, target = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    checkpoint.save(tmp_path / "last.pt", source, 5, Cfg())
    state = checkpoint.load(tmp_path / "last.pt", target)
    assert state["step"] == 5
    assert torch.equal(source.weight, target.weight)
