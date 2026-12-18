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

import collections
import contextlib
import os
import queue as _queue
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.multiprocessing as mp

from foldjet.utils import seed as seeding

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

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


def _record_stream_tree(value: Any, stream: torch.cuda.Stream) -> None:
    if isinstance(value, torch.Tensor):
        if value.is_cuda:
            value.record_stream(stream)
    elif isinstance(value, dict):
        for item in value.values():
            _record_stream_tree(item, stream)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _record_stream_tree(item, stream)


class SideStreamPrefetch:
    """Capture-safe batch prefetcher: CPU pull thread + main-thread side-stream H2D.

    A background thread pulls CPU batches from ``source`` (overlapping DataLoader
    IPC/unpickling with GPU compute without making any CUDA calls from the
    background thread). The main thread enqueues ``transfer_fn`` on a dedicated
    CUDA side stream one batch ahead, so H2D transfer overlaps with GPU kernels
    on the main stream and can never race with ``capture_graph()``.

    ``threaded=True``: the side-stream transfers run on a second thread, so a batch's tens of pageable host-to-device
    copies (each one a host wait) no longer take the launching thread's time; the batch is ready on the main stream by
    an event as before. ``capture_graph`` captures per thread, so the copies may overlap a capture.
    """

    def __init__(
        self,
        source: Iterable[Any],
        transfer_fn: Callable[[Any], Any],
        *,
        device: torch.device | None = None,
        maxsize: int = 2,
        threaded: bool = False,
    ) -> None:
        self._threaded = threaded
        self._source = source
        self._transfer_fn = transfer_fn
        self._device = device or torch.device("cuda", torch.cuda.current_device())
        self._maxsize = max(1, int(maxsize))

    def __len__(self) -> int:
        return len(self._source)  # type: ignore[arg-type]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._source, name)

    def _iter_threaded(self, cpu_ready, side, end, stop, producer) -> Iterator[Any]:  # noqa: ANN001
        gpu_ready: _queue.Queue[Any] = _queue.Queue(maxsize=self._maxsize)

        def move() -> None:
            try:
                with torch.cuda.device(self._device):
                    while not stop.is_set():
                        try:
                            got = cpu_ready.get(timeout=0.1)
                        except _queue.Empty:
                            continue
                        if got is end or isinstance(got, BaseException):
                            gpu_ready.put(got)
                            return
                        with torch.cuda.stream(side):
                            moved = self._transfer_fn(got)
                            ev = torch.cuda.Event()
                            ev.record(side)
                        while not stop.is_set():
                            try:
                                gpu_ready.put((moved, ev), timeout=0.1)
                                break
                            except _queue.Full:
                                continue
            except BaseException as error:  # noqa: BLE001
                gpu_ready.put(error)

        mover = threading.Thread(target=move, daemon=True, name="foldjet-h2d")
        mover.start()
        try:
            while True:
                got = gpu_ready.get()
                if got is end:
                    return
                if isinstance(got, BaseException):
                    raise got
                moved, ev = got
                main = torch.cuda.current_stream(self._device)
                main.wait_event(ev)
                _record_stream_tree(moved, main)
                yield moved
        finally:
            stop.set()
            with contextlib.suppress(_queue.Empty):
                while True:
                    cpu_ready.get_nowait()
            with contextlib.suppress(_queue.Empty):
                while True:
                    gpu_ready.get_nowait()
            mover.join(timeout=5.0)
            producer.join(timeout=5.0)

    def __iter__(self) -> Iterator[Any]:  # noqa: C901
        cpu_ready: _queue.Queue[Any] = _queue.Queue(maxsize=self._maxsize)
        stop = threading.Event()
        end = object()

        def produce() -> None:
            try:
                for item in self._source:
                    if stop.is_set():
                        return
                    while not stop.is_set():
                        try:
                            cpu_ready.put(item, timeout=0.1)
                            break
                        except _queue.Full:
                            continue
                cpu_ready.put(end)
            except BaseException as error:  # noqa: BLE001
                cpu_ready.put(error)

        thread = threading.Thread(
            target=produce, daemon=True, name="foldjet-cpu-prefetch"
        )
        thread.start()
        side = torch.cuda.Stream(self._device)

        def pull_next_to_gpu() -> tuple[Any, torch.cuda.Event] | None:
            got = cpu_ready.get()
            if got is end:
                return None
            if isinstance(got, BaseException):
                raise got
            with torch.cuda.stream(side):
                moved = self._transfer_fn(got)
                ev = torch.cuda.Event()
                ev.record(side)
            return moved, ev

        if self._threaded:
            yield from self._iter_threaded(cpu_ready, side, end, stop, thread)
            return

        try:
            staged = pull_next_to_gpu()
            while staged is not None:
                moved, ev = staged
                main = torch.cuda.current_stream(self._device)
                main.wait_event(ev)
                _record_stream_tree(moved, main)
                staged = pull_next_to_gpu()
                yield moved
        finally:
            stop.set()
            with contextlib.suppress(_queue.Empty):
                while True:
                    cpu_ready.get_nowait()
            thread.join(timeout=5.0)


def _lightning_logger_connectors() -> list[tuple[Any, Any]]:
    """Return installed ``(_LoggerConnector, apply_to_collection)`` pairs."""
    found: list[tuple[Any, Any]] = []
    seen: set[int] = set()
    candidates = (
        (
            "lightning.pytorch.trainer.connectors.logger_connector.logger_connector",
            "lightning.fabric.utilities.apply_func",
        ),
        (
            "pytorch_lightning.trainer.connectors.logger_connector.logger_connector",
            "lightning_utilities.core.apply_func",
        ),
    )
    for mod_name, apply_mod_name in candidates:
        try:
            mod = __import__(mod_name, fromlist=["_LoggerConnector"])
            apply_mod = __import__(apply_mod_name, fromlist=["apply_to_collection"])
        except ImportError:
            continue
        cls = getattr(mod, "_LoggerConnector", None)
        apply_fn = getattr(apply_mod, "apply_to_collection", None)
        if cls is not None and apply_fn is not None and id(cls) not in seen:
            seen.add(id(cls))
            found.append((cls, apply_fn))
    return found


@contextlib.contextmanager
def deferred_lightning_logging() -> Iterator[None]:  # noqa: C901, PLR0915
    """Defer Lightning's training-step scalar sync by one logging interval.

    Works with both ``lightning.pytorch`` (RFD4) and ``pytorch_lightning``
    (BoltzGen). Instead of blocking the GPU on every logging step to convert
    GPU scalar tensors to Python floats, scalars are copied asynchronously to
    pinned host memory and flushed at the next logging step (and before
    validation or epoch end).
    """
    connectors = _lightning_logger_connectors()
    if not connectors:
        yield
        return

    pending: list[tuple[Any, Any, Any, Any, list[int], Any, Any, Any]] = []

    def flush() -> None:
        while pending:
            orig_log, apply_fn, conn, metrics, step, ids, host, done = pending.pop(0)
            if done is not None:
                done.synchronize()
            known = (
                dict(zip(ids, host.tolist(), strict=True)) if host is not None else {}
            )
            scalars = apply_fn(
                metrics, torch.Tensor, lambda t, k=known: k.get(id(t), t)
            )
            orig_log(conn, scalars, step)

    saved: list[tuple[Any, Any, Any]] = []
    for cls, apply_fn in connectors:
        log_metrics = cls.log_metrics
        epoch_metrics = cls.update_train_epoch_metrics
        saved.append((cls, log_metrics, epoch_metrics))

        def make_deferred(orig_log: Any, apply_f: Any) -> Any:
            def deferred(self: Any, metrics: Any, step: Any = None) -> None:
                if not self.trainer.loggers or not metrics:
                    return
                if not self.trainer.training:
                    flush()
                    orig_log(self, metrics, step)
                    return
                metrics = dict(metrics)
                if step is None:
                    step_metric = metrics.pop("step", None)
                    if step_metric is not None:
                        step = int(step_metric)
                    else:
                        metrics.setdefault("epoch", self.trainer.current_epoch)
                        step = self.trainer.fit_loop.epoch_loop._batches_that_stepped  # noqa: SLF001
                leaves: list[torch.Tensor] = []
                apply_f(metrics, torch.Tensor, leaves.append)
                gpu = [
                    t
                    for t in leaves
                    if t.is_cuda and t.numel() == 1 and t.is_floating_point()
                ]
                host = done = None
                if gpu:
                    host = torch.empty(len(gpu), dtype=torch.float32, pin_memory=True)
                    host.copy_(
                        torch.stack([t.detach().float().reshape(()) for t in gpu]),
                        non_blocking=True,
                    )
                    done = torch.cuda.Event()
                    done.record()
                flush()
                pending.append(
                    (
                        orig_log,
                        apply_f,
                        self,
                        metrics,
                        step,
                        [id(t) for t in gpu],
                        host,
                        done,
                    )
                )

            return deferred

        def make_epoch_end(orig_epoch: Any) -> Any:
            def epoch_end(self: Any) -> None:
                orig_epoch(self)
                flush()

            return epoch_end

        cls.log_metrics = make_deferred(log_metrics, apply_fn)
        cls.update_train_epoch_metrics = make_epoch_end(epoch_metrics)

    try:
        yield
    finally:
        for cls, log_metrics, epoch_metrics in saved:
            cls.log_metrics = log_metrics
            cls.update_train_epoch_metrics = epoch_metrics
        with contextlib.suppress(Exception):
            flush()


class CpuPrefetchLoader:
    """Wrap a DataLoader to overlap IPC/unpickling in a background CPU thread.

    Zero CUDA calls run in the worker thread, so it is 100% CUDA-graph capture-safe
    and drop-in compatible with PyTorch Lightning (delegates ``__len__`` and attributes).
    """

    def __init__(self, loader: Any, *, maxsize: int = 4) -> None:
        self._loader = loader
        self._maxsize = max(1, int(maxsize))

    def __len__(self) -> int:
        return len(self._loader)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)

    def __iter__(self) -> Iterator[Any]:
        sentinel = object()
        ready: _queue.Queue[Any] = _queue.Queue(maxsize=self._maxsize)
        stop = threading.Event()

        def produce() -> None:
            try:
                for batch in self._loader:
                    if stop.is_set():
                        return
                    while not stop.is_set():
                        try:
                            ready.put(batch, timeout=0.05)
                            break
                        except _queue.Full:
                            continue
            except BaseException as exc:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    ready.put(exc, timeout=1.0)
                return
            with contextlib.suppress(Exception):
                ready.put(sentinel, timeout=1.0)

        thread = threading.Thread(target=produce, daemon=True, name="foldjet-cpu-loader")
        thread.start()
        try:
            while True:
                item = ready.get()
                if item is sentinel:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            with contextlib.suppress(_queue.Empty):
                while True:
                    ready.get_nowait()
            thread.join(timeout=5.0)


def configured_loader_factory(
    loader_cls: Any,
    *,
    fork: bool = True,
    unpinned: bool = True,
    persistent: bool = True,
    cpu_prefetch: bool = False,
) -> Callable[..., Any]:
    """Wrap an upstream ``DataLoader`` factory with FoldJet's capture-safe defaults."""

    def factory(*args: Any, **kwargs: Any) -> Any:
        if unpinned:
            kwargs["pin_memory"] = False
        has_workers = bool(kwargs.get("num_workers", 0))
        if fork and has_workers:
            kwargs["multiprocessing_context"] = FORK_CONTEXT
        if persistent and has_workers:
            kwargs["persistent_workers"] = True
        loader = loader_cls(*args, **kwargs)
        if cpu_prefetch and has_workers:
            return CpuPrefetchLoader(loader, maxsize=4)
        return loader

    return factory


class ParsedStructureCache:
    """Bounded per-process LRU cache for natively parsed structures (copy-on-read).

    Shared across design loaders (e.g. RFD4 Flow/AE training) so repeated epochs or
    re-sampled structures do not re-parse raw mmCIF files, biological assemblies,
    and bond/stereochemistry tables from scratch on every item.
    """

    def __init__(self, max_entries: int = 512) -> None:
        self.max_entries = max(0, int(max_entries))
        self._entries: collections.OrderedDict[tuple[Any, ...], Any] = collections.OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _file_stamp(path: Path) -> tuple[str, int, int] | None:
        try:
            st = os.stat(path)
        except OSError:
            return None
        return (str(path), st.st_mtime_ns, st.st_size)

    def get_or_parse(
        self,
        path: Path,
        config_key: Any,
        parse_fn: Callable[[], Any],
        copy_fn: Callable[[Any], Any],
    ) -> Any:
        if self.max_entries <= 0:
            return parse_fn()
        stamp = self._file_stamp(path)
        if stamp is None:
            return parse_fn()
        key = (stamp, config_key)
        cached = self._entries.get(key)
        if cached is not None:
            self._entries.move_to_end(key)
            self.hits += 1
            return copy_fn(cached)
        self.misses += 1
        value = parse_fn()
        self._entries[key] = value
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return copy_fn(value)

    def clear(self) -> None:
        self._entries.clear()
        self.hits = 0
        self.misses = 0


_STRUCTURE_CACHE = ParsedStructureCache()


def get_structure_cache() -> ParsedStructureCache:
    """Return the process-local shared :class:`ParsedStructureCache`."""
    return _STRUCTURE_CACHE
