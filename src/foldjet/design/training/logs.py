# ruff: noqa: T201 - progress lines of a long command
"""The log row ``step=.. loss=.. ms_per_step=.. data_wait_fraction=..``."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path


def format_row(row: dict) -> str:
    """Return one progress line: ``key=value`` pairs, floats to 5 digits."""
    return " ".join(
        f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
    )


def require_finite(step: int, value: float) -> None:
    """Raise when the window's loss is not finite."""
    if not math.isfinite(value):
        message = f"step {step}: the loss is {value}"
        raise FloatingPointError(message)


class RunLog:
    """Append rows to ``<out>/log.jsonl`` and print them."""

    def __init__(self, out: Path) -> None:
        self.file = (out / "log.jsonl").open("a")

    def __call__(self, row: dict) -> None:
        """Write and print one row."""
        self.file.write(json.dumps(row) + "\n")
        self.file.flush()
        print(format_row(row), flush=True)


class Meter:
    """Steps, host data wait and wall time of one log window."""

    def __init__(self) -> None:
        self.reset(0.0)

    def reset(self, captured: float) -> None:
        """Start a window (``captured``: capture seconds so far, not step time)."""
        self.mark, self.wait, self.steps, self.captured = time.time(), 0.0, 0, captured

    def skip(self, seconds: float) -> None:
        """Leave ``seconds`` (validation, saving) out of the window."""
        self.mark += seconds

    def timing(self, captured: float) -> dict[str, float]:
        """Return ``ms_per_step`` and ``data_wait_fraction`` of the window."""
        elapsed = time.time() - self.mark - (captured - self.captured)
        return {
            "ms_per_step": 1000 * elapsed / self.steps,
            "data_wait_fraction": self.wait / elapsed,
        }


def dump_summary(
    summary: dict,
    path: Path | None,
    *,
    tag: str | None = None,
    indent: int | None = None,
) -> None:
    """Write ``summary`` as JSON to ``path``; ``tag``: print it as ``TAG {json}``."""
    text = json.dumps(summary, indent=indent)
    if tag is not None:
        print(f"{tag} {text}")
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
