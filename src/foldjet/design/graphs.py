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

__all__ = ["capture_step", "refresh_static", "static_mode"]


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
    static: str | None = "inputs",
    model: str = "",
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
    * ``static``: the engine's capture scopes the warm-up and the capture run under, so a replay re-runs none of the
      kernels that make a weight pack or a per-item table (token pack vectors, a pair's bias; PXDesign: 1.16-1.19x of the
      replay). ``"inputs"`` (default): ``static_weights()`` + ``static_inputs()``: the weights AND the conditioning / pair
      tensors the step reads keep their contents between replays; a caller that refills them in place for a new item calls
      :func:`refresh_static` on the graph before the next replay. ``"weights"``: only the weights are fixed (a step
      whose input buffers are reloaded between replays). ``None``: neither (a step whose weights change: training,
      BindCraft's swapped parameter sets, and ``around`` = ``mutable_weights``, which the engine forbids with
      ``static_weights``). ``model`` names the model for the config switches of :func:`static_mode`. A tensor made
      inside the step is never served from an eager entry (the engine keys the entries on the storage of their input).
      The handle the graph reads is kept on the graph (``graph.static_tables``).
    """
    scope = _static_scope(static, model) if around is None else contextlib.nullcontext()
    side = stream if stream is not None else torch.cuda.Stream()
    with scope as tables:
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
    if tables is not None:
        graph.static_tables = tables  # the graph reads what the handle holds: it lives as long as the graph
    return graph, out


def static_mode(static: str | None, model: str = "") -> str | None:
    """Return what a capture is declared static: ``"inputs"`` (weights and conditioning / pair inputs), ``"weights"`` or ``None``.

    Config ``design.static = false`` switches the scopes off for every model, an entry ``"<model>=0"`` of ``design.static_models`` for one
    (``"<model>=weights"`` keeps only the weights static): the A/B tools set them with ``scoped_config``.
    """
    from foldjet.config import get_config  # noqa: PLC0415

    design = get_config().design
    if static is None or not design.static:
        return None
    value = ""
    if model:
        for entry in design.static_models:
            name, _, setting = entry.partition("=")
            if name.strip().lower() == model.lower():
                value = setting.strip()
    if value == "0":
        return None
    return "weights" if value == "weights" else static


def _static_scope(static: str | None, model: str) -> AbstractContextManager[Any]:
    mode = static_mode(static, model)
    if mode is None:
        return _Scope(None)
    if mode == "weights":
        from foldjet.modules.engine.capture import static_weights  # noqa: PLC0415

        return _Scope(static_weights())
    from foldjet.models.execution import _static_inputs  # noqa: PLC0415

    return _static_inputs(on=True)


class _Scope(contextlib.AbstractContextManager):
    """A context manager (or none) that enters as ``None``."""

    def __init__(self, inner: AbstractContextManager[Any] | None) -> None:
        self.inner = inner

    def __enter__(self) -> None:
        if self.inner is not None:
            self.inner.__enter__()

    def __exit__(self, *exc: object) -> bool | None:
        return None if self.inner is None else self.inner.__exit__(*exc)


def refresh_static(graph: torch.cuda.CUDAGraph) -> int:
    """Re-make the engine tables hoisted from a graph's conditioning / pair inputs after those were refilled IN PLACE for a new item.

    Calls the engine's ``StaticTables.refresh``; returns the number refreshed (0 for a graph captured without the static scopes).
    """
    tables = getattr(graph, "static_tables", None)
    return 0 if tables is None or not hasattr(tables, "refresh") else int(tables.refresh())
