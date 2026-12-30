"""CUDA-graph helpers of the trainers: one captured graph per key, on the shared capture path."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch

from foldjet.models.execution import capture_graph

if TYPE_CHECKING:
    import contextlib
    from collections.abc import Callable, Hashable


def ambient_autocast() -> Callable[[], contextlib.AbstractContextManager]:
    """Return a factory of the caller's autocast state, without the weight-cast cache.

    A cast made during a capture would live in the graph pool and be cached by the
    enclosing eager autocast, so a captured forward re-enters the ambient autocast
    through this factory (``with ambient_autocast()():`` or keep the factory).
    """
    on = torch.is_autocast_enabled()
    dtype = torch.get_autocast_dtype("cuda") if on else torch.bfloat16
    return lambda: torch.autocast("cuda", enabled=on, dtype=dtype, cache_enabled=False)


class GraphCache:
    """Graphs by key: a side-stream warm-up, then ``capture_graph`` in one pool."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.pool = torch.cuda.graph_pool_handle() if enabled else None
        self.stream = torch.cuda.Stream()
        self.graphs: dict[Hashable, tuple[torch.cuda.CUDAGraph, object]] = {}
        self.capture_seconds = 0.0

    def __contains__(self, key: object) -> bool:
        return key in self.graphs

    def __len__(self) -> int:
        return len(self.graphs)

    def capture(
        self,
        key: Hashable,
        run: Callable[[], object],
        warmup: Callable[[], object] | None = None,
        *,
        warm: int = 1,
        release_cache: bool = True,
        prepare: Callable[[], object] | None = None,
    ) -> object:
        """Capture ``run`` under ``key`` and return its static outputs.

        ``prepare`` runs first (static buffers); ``warmup`` runs ``warm`` times on
        a side stream, off the graph.
        """
        torch.cuda.synchronize()  # queued steps are not capture time
        began = time.time()
        if prepare is not None:
            prepare()
        torch.cuda.synchronize()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(warm if warmup is not None else 0):
                warmup()  # type: ignore[misc]
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()
        with capture_graph(pool=self.pool, release_cache=release_cache) as graph:
            out = run()
        torch.cuda.synchronize()
        self.graphs[key] = (graph, out)
        self.capture_seconds += time.time() - began
        return out

    def replay(self, key: Hashable) -> object:
        """Replay ``key``'s graph; returns its (static) output."""
        graph, out = self.graphs[key]
        graph.replay()
        return out
