"""The one way a design model captures its replayed step.

Every design model that replays a step from a CUDA graph warms the step up on a side
stream (cuBLAS algorithm choice, lazily loaded kernels and workspaces are made outside
the capture), waits for that stream, and captures the step through
:func:`foldjet.models.execution.capture_graph` -- never ``torch.cuda.CUDAGraph`` or
``torch.cuda.graph`` directly, so every capture gets ``own_cublas_workspace`` and the
thread-local capture error mode with it.

The simple form is what AlphaProtein Novo, ESM3 and ESM-IF1 use::

    self.graph, out = capture_step(self._body)

The further arguments are for a model that already owns the stream its graph is captured
on (BindCraft / BindCraft2: a loop's second graph shares the first's stream, connector
and parameter buffer, and a run that swaps parameter sets captures under the engine's
``mutable_weights``).
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import torch

from foldjet.models.execution import capture_graph

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

__all__ = ["capture_step"]


def capture_step(
    body: Callable[[], Any],
    *,
    warmup: int = 2,
    pool: Any = None,
    reset: Callable[[], None] | None = None,
    stream: torch.cuda.Stream | None = None,
    prepare: Callable[[], None] | None = None,
    warm: Callable[[int], None] | None = None,
    around: AbstractContextManager[Any] | None = None,
    synchronize: bool = True,
) -> tuple[torch.cuda.CUDAGraph, Any]:
    """Warm ``body`` up on a side stream, capture one call; return ``(graph, result)``.

    * ``reset`` (a model's "put the static buffers back as they were") runs before and
      after the capture, so the warm-up and the capture do not leave the step's state
      moved on; ``pool`` is a shared graph memory pool for a model that captures several
      steps.
    * ``stream``: capture on this stream instead of a new one (a model whose graphs
      share a stream, so what one of them created on it is valid in the next).
    * ``prepare`` runs inside the side stream before the warm-ups: what a capture needs
      created on that stream (a connector's sliced views remember the stream they were
      made on). ``warm(i)`` replaces ``body()`` as the i-th warm-up call.
    * ``around``: a context manager entered around the capture only
      (``mutable_weights``).
    * ``synchronize``: whole-device synchronize after the warm-ups (off for a caller
      that runs several captures in one go and keeps its own ordering).
    """
    side = stream if stream is not None else torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        if prepare is not None:
            prepare()
        for index in range(warmup):
            if warm is not None:
                warm(index)
            else:
                body()
    torch.cuda.current_stream().wait_stream(side)
    if synchronize:
        torch.cuda.synchronize()
    if reset is not None:
        reset()
    held = around or contextlib.nullcontext()
    with held, capture_graph(pool=pool, stream=stream) as graph:
        out = body()
    if reset is not None:
        reset()
    return graph, out
