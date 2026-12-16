"""Shared DataLoader configuration and multiprocessing helpers for design models.

BoltzGen, RFD4-Proteina, and PXDesign all wrap upstream ``torch.utils.data.DataLoader``
instances with the same capture-safe, low-overhead invariants:

* ``pin_memory=False`` — a worker's background pinning thread calls ``cudaHostAlloc``
  which fails concurrent CUDA graph capture with ``cudaErrorStreamCaptureUnsupported``.
* ``multiprocessing_context="fork"`` — avoids the ~4.9 s/worker ``spawn`` interpreter
  startup cost when CUDA is already initialised.
* ``file_system`` tensor sharing strategy — avoids the ~40 ms/design file-descriptor
  resource-sharer GIL stall between worker and parent processes.
* Deterministic per-worker seeding derived from the run seed and loader ordinal.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import torch.multiprocessing as mp

from foldjet.utils import seed as seeding

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

#: Fork start method for DataLoader workers.
FORK_CONTEXT = "fork"


def configure_loader(
    loader: Any,
    *,
    num_workers: int | None = None,
    prefetch_factor: int | None = None,
    fork: bool = True,
    unpinned: bool = True,
    worker_init_fn: Callable[[int], None] | None = None,
    seed_run: int | None = None,
    loader_ordinal: int = 0,
) -> Any:
    """Apply FoldJet's capture-safe fork/unpinned/seeded defaults to a DataLoader."""
    if num_workers is not None:
        loader.num_workers = int(num_workers)
    if prefetch_factor is not None and getattr(loader, "num_workers", 0):
        loader.prefetch_factor = int(prefetch_factor)
    if worker_init_fn is not None and getattr(loader, "num_workers", 0):
        loader.worker_init_fn = worker_init_fn
    if getattr(loader, "num_workers", 0):
        if fork:
            loader.multiprocessing_context = FORK_CONTEXT
        if unpinned:
            loader.pin_memory = False
        if seed_run is not None:
            seed_loader_workers(loader, seed_run, loader_ordinal)
    return loader


def seed_loader_workers(loader: Any, run_seed: int, ordinal: int) -> None:
    """Seed forked DataLoader workers deterministically."""
    if not getattr(loader, "num_workers", 0):
        return
    inner = loader.worker_init_fn

    def worker_init(worker_id: int) -> None:
        if inner is not None:
            inner(worker_id)
        seeding.seed_all(seeding.derive(run_seed, "loader", ordinal, worker_id))

    loader.worker_init_fn = worker_init
    loader.generator = seeding.sample_generator(
        seeding.derive(run_seed, "loader", ordinal), 0
    )


@contextlib.contextmanager
def file_system_sharing() -> Iterator[None]:
    """Use ``file_system`` tensor sharing (avoids fd-passing GIL stalls)."""
    previous = mp.get_sharing_strategy()
    if "file_system" in mp.get_all_sharing_strategies():
        mp.set_sharing_strategy("file_system")
    try:
        yield
    finally:
        mp.set_sharing_strategy(previous)


def unpinned_loader_factory(inner: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap an upstream ``DataLoader`` factory so loaders are built unpinned."""

    def data_loader(*args: Any, **options: Any) -> Any:
        return inner(*args, **{**options, "pin_memory": False})

    return data_loader
