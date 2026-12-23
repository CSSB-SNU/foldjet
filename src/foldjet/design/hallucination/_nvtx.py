"""NVTX ranges around the host's own phases, off unless ``design.hallucination.nvtx`` is set.

A profile of a whole command says *that* the card was idle between two kernels; what
it cannot say is which statement of the host held the next launch back. The ranges
here are what ``nsys`` then attributes each gap to. Off, ``phase(name)`` is one shared
``nullcontext`` -- no push, no pop, no allocation.
"""

from __future__ import annotations

import contextlib

from foldjet.config import get_config

_ON = get_config().design.hallucination.nvtx
_OFF = contextlib.nullcontext()


class _Range:
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> None:
        import torch  # noqa: PLC0415

        torch.cuda.nvtx.range_push(self.name)

    def __exit__(self, *exc: object) -> None:
        import torch  # noqa: PLC0415

        torch.cuda.nvtx.range_pop()


def phase(name: str) -> contextlib.AbstractContextManager[None]:
    """A named range over a ``with`` block (a no-op when profiling is off)."""
    return _Range(name) if _ON else _OFF
