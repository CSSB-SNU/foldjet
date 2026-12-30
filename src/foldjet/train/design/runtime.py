"""Run-wide settings every design trainer shares (entered once by ``design train``)."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

from foldjet.config import get_config
from foldjet.runtime.utils import seed as seeding

if TYPE_CHECKING:
    from collections.abc import Iterator


@contextlib.contextmanager
def deterministic_run() -> Iterator[None]:
    """With ``runtime.deterministic=1``: torch's deterministic algorithms, whole run.

    One owner for every trainer (:func:`foldjet.runtime.utils.seed.seed_context`: torch's
    deterministic mode, warn only, plus the cuBLAS workspace setting, restored on
    exit). The mode is global, so it is in force while the graphs are captured and
    a replay keeps the chosen kernels.

    RFD4's autoencoder needs it to be reproducible run to run:
    ``torch.nn.Embedding``'s backward adds the rows of a table in an order that
    changes between runs (CUDA atomics), so its weights differ in the last bit from
    the first update on and a bf16 rounding flips within a few hundred steps. Not
    upstream's own ``torch_deterministic`` (that also turns the fused attention
    backends off).
    """
    with seeding.seed_context(None, deterministic=get_config().runtime.deterministic):
        yield
