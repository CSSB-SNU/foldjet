"""The :class:`Trainer` base: one loop for the trainers that own their loop.

A model plugs in with the hooks below; the loop does the rest: config and log
files, resume, the data loader, precapture, the steady-window meter, log rows,
the periodic hook (validation, checkpoints) and the final checkpoint.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import TYPE_CHECKING

import torch

from foldjet.models.design.shared import dataloader as dl
from foldjet.models.design.shared import report
from foldjet.runtime.utils import seed as seeding
from foldjet.train.design import checkpoint
from foldjet.train.design.logs import Meter, RunLog

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path


def make_loader(
    stream: Iterable, *, workers: int, prefetch: int
) -> torch.utils.data.DataLoader:
    """Return the batch stream of a run: forked workers, ``prefetch`` ahead each."""
    loader = torch.utils.data.DataLoader(
        stream,
        batch_size=None,
        num_workers=workers,
        pin_memory=False,
        prefetch_factor=prefetch if workers else None,
    )
    dl.configure_loader(loader, fork=True, unpinned=True)
    return loader


def announce(
    model: str,
    modules: Mapping[str, str],
    *,
    detail: str | None = None,
    triton: str = "none",
) -> None:
    """Print the backend line of a training command (``<model>: backends: ...``)."""
    report.say_backends(model, modules, detail=detail, triton=triton)


def seed_process(seed: int) -> None:
    """Seed the run's own random streams."""
    seeding.seed_all(seeding.derive(seed, "process"))


class Trainer:
    """Template of a training run; subclasses supply the model-specific hooks.

    ``config`` is the model's config dataclass (written to ``config.json`` and into
    every checkpoint), ``out`` the run directory, ``model`` the module whose state
    is ``last.pt``'s ``"model"``, ``graphs`` a ``GraphCache`` (or ``None``) whose
    capture seconds are not step time.
    """

    model: torch.nn.Module
    config: object
    out: Path
    graphs: object
    history: list[dict]
    record: RunLog
    #: whether ``precapture`` gets the first batch (False: the model builds its own)
    wants_first_batch = True

    def build_loader(self, step0: int) -> torch.utils.data.DataLoader:
        """Return the batch stream, starting at batch ``step0``."""
        raise NotImplementedError

    def precapture(self, first: object) -> None:
        """Capture before the first step (``first``: the first batch or ``None``)."""

    def continues(self, step: int) -> bool:
        """Return whether step ``step + 1`` runs."""
        raise NotImplementedError

    def step(self, batch: object, step: int) -> None:
        """Run one optimiser step (``step``: its number from 1); keep the stats."""
        raise NotImplementedError

    def log_due(self, step: int) -> bool:
        """Return whether a log row is written after step ``step``."""
        raise NotImplementedError

    def row(self, step: int, steps: int, timing: dict[str, float]) -> dict | None:
        """Return the window's log row (``steps`` steps) and reset the window.

        ``None``: the row follows later (:meth:`flush`, or the next call), so the
        device queue is not drained here.
        """
        raise NotImplementedError

    def flush(self) -> list[dict]:
        """Return the rows that :meth:`row` still owes at the end of the run."""
        return []

    def after_step(self, step: int) -> float:
        """Do the periodic work after ``step``; return the seconds the window skips."""
        return 0.0

    def finish(self, step: int) -> dict:
        """End the run: final validation and checkpoint; return the summary."""
        raise NotImplementedError

    def save(self, path: Path, step: int) -> None:
        """Write the checkpoint ``path``."""
        raise NotImplementedError

    def captured(self) -> float:
        """Return the capture seconds so far."""
        return 0.0 if self.graphs is None else self.graphs.capture_seconds

    def prepare_run(self) -> Path:
        """Create the run directory with ``config.json`` and ``log.jsonl``."""
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(
            json.dumps(asdict(self.config), indent=2)  # type: ignore[call-overload]
        )
        self.record = RunLog(self.out)
        return self.out

    def resume(self, *, enabled: bool) -> tuple[int, dict | None]:
        """Return ``(step, state)`` of ``last.pt`` (``(0, None)``: a fresh run)."""
        state = checkpoint.resume(self.out / "last.pt", self.model, enabled=enabled)
        return (0, None) if state is None else (int(state["step"]), state)

    def fit(self, step: int = 0) -> tuple[int, list[dict]]:
        """Run from step ``step``; return ``(last step, the log rows)``."""
        history: list[dict] = []
        meter = Meter()
        loader = self.build_loader(step)
        with dl.file_system_sharing():
            iterator = iter(loader)
            pending = next(iterator) if self.wants_first_batch else None
            self.precapture(pending)
            meter.reset(self.captured())
            while self.continues(step):
                before = time.time()
                batch = pending if pending is not None else next(iterator)
                pending = None
                meter.wait += time.time() - before
                step += 1
                self.step(batch, step)
                meter.steps += 1
                if self.log_due(step):
                    row = self.row(step, meter.steps, meter.timing(self.captured()))
                    if row is not None:
                        history.append(row)
                        self.record(row)
                    meter.reset(self.captured())
                meter.skip(self.after_step(step))
        for row in self.flush():
            history.append(row)
            self.record(row)
        self.history = history
        return step, history
