"""The one way a design model captures its replayed step.

Every design model that replays a step from a CUDA graph warms the step up on a side
stream (cuBLAS algorithm choice, lazily loaded kernels and workspaces are made outside
the capture), waits for that stream, and captures the step through
:func:`foldjet.models.execution.capture_graph` -- never ``torch.cuda.CUDAGraph`` or
``torch.cuda.graph`` directly, so every capture gets ``own_cublas_workspace`` and the
thread-local capture error mode with it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from foldjet.models.execution import capture_graph

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["capture_step"]


def capture_step(
    body: Callable[[], Any],
    *,
    warmup: int = 2,
    pool: Any = None,
    reset: Callable[[], None] | None = None,
) -> tuple[torch.cuda.CUDAGraph, Any]:
    """Warm ``body`` up on a side stream, capture one call; return ``(graph, result)``.

    ``reset`` (a model's "put the static buffers back as they were") runs before and
    after the capture, so the warm-up and the capture do not leave the step's state
    moved on. ``pool`` is a shared graph memory pool for a model that captures several
    steps.
    """
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    if reset is not None:
        reset()
    with capture_graph(pool=pool) as graph:
        out = body()
    if reset is not None:
        reset()
    return graph, out
