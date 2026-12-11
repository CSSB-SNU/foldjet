"""Progress display for the slow first-use steps (downloads, conversions).

Drawn on stderr with rich; on a non-terminal (a log file) rich prints nothing
live, so batch logs keep only the plain status lines.
"""
# ruff: noqa: PLC0415 - rich loads only when a bar is shown

from __future__ import annotations

from typing import Any


def bar(description: str, total: int) -> Any:
    """Return a byte progress bar (size, speed, time left); use as a context."""
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        TextColumn,
        TimeRemainingColumn,
        TransferSpeedColumn,
    )

    progress = Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=Console(stderr=True),
    )
    progress.add_task(description, total=total)
    return progress


def spinner(description: str) -> Any:
    """Return a spinner with elapsed time, for steps without a byte count."""
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    progress = Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        TimeElapsedColumn(),
        console=Console(stderr=True),
        transient=True,
    )
    progress.add_task(description, total=None)
    return progress
