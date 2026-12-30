"""Running an upstream training ``main()`` (RFD4's Lightning scripts) from a trainer."""

from __future__ import annotations

import contextlib
import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@contextlib.contextmanager
def launched(argv: list[str], data: Path) -> Iterator[None]:
    """Make the process look like upstream's command line ``argv`` for the block.

    ``DATA_PATH`` is ``data`` and Weights & Biases is off unless the caller's
    environment says otherwise; ``sys.argv`` is restored on exit.
    """
    os.environ.setdefault("DATA_PATH", str(data.resolve()))
    os.environ.setdefault("WANDB_MODE", "disabled")
    previous = sys.argv
    sys.argv = argv
    try:
        yield
    finally:
        sys.argv = previous
