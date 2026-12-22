"""Let the host work after one RFD4 design run while the card samples the next.

Upstream's generation loop is serial. After a design's last sampler step the card is
finished with it, and what follows is host work -- the tensors turned into an AtomArray
(``Proteina._process_single_sample_to_atom_array``: per token, a template, an insertion,
masks over the whole array) and the AtomArray written as mmCIF
(``_stage_generated_structure``) -- about **0.27 s of 1.5 s** per design on an H100,
during which the card has nothing queued. The next design does not depend on either.

This context moves exactly those two calls to one worker thread, in order:

* ``_process_single_sample_to_atom_array`` is given CPU copies of its tensors (the copy
  is the synchronisation the call made anyway) and returns at once with a
  :class:`Pending`, a ``dict`` that holds the keys the caller sets itself and runs the
  real function in the worker; the first access to anything else waits for it.
* ``_build_staged_payload`` and ``MetricsPool.submit_generated_structure`` see a
  ``Pending`` and queue their own work behind it, so the CIF is written by the worker
  too. The future they leave in the pool is the one upstream drains at the end.

Nothing is computed differently -- the same functions, on the same values, in the same
order; only the thread differs, and a failure surfaces when upstream drains its futures
(at the end of the run) instead of in the design that caused it. ``FOLDJET_OFF=overlap``
switches it off. At most :data:`BACKLOG` designs wait at once, so a slow disk slows the
run instead of filling the memory.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

__all__ = ["BACKLOG", "Pending", "overlapped_host_work"]

#: Designs whose host work may be outstanding before the next one waits.
BACKLOG = 16


#: What ``_process_single_sample_to_atom_array`` returns. Every other key of a result is
#: set by the caller (its ids, a search reward, the trajectories) and never waits.
RESULT_KEYS = (
    "generated_atom_array",
    "input_atom_array",
    "full_array_with_unindexed",
    "predicted_insertion_mapping",
)


class Pending(dict):
    """A result being computed: the caller's keys at once, the real ones on demand."""

    def __init__(self, future: concurrent.futures.Future) -> None:
        super().__init__()
        self.future = future

    def _real(self) -> dict:
        return self.future.result()

    def whole(self) -> dict:
        """Return a plain ``dict`` of everything (waits)."""
        return {**self._real(), **dict(dict.items(self))}

    def __getitem__(self, key: str) -> Any:
        if key in RESULT_KEYS and not dict.__contains__(self, key):
            return self._real()[key]
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in RESULT_KEYS and not dict.__contains__(self, key):
            return self._real().get(key, default)
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        if key in RESULT_KEYS:
            return True
        return super().__contains__(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.whole())

    def __len__(self) -> int:
        return len(self.whole())

    def keys(self):  # noqa: ANN201, D102
        return self.whole().keys()

    def values(self):  # noqa: ANN201, D102
        return self.whole().values()

    def items(self):  # noqa: ANN201, D102
        return self.whole().items()

    def copy(self) -> dict:  # noqa: D102
        return self.whole()

    def __bool__(self) -> bool:  # noqa: D105
        return True


class Deferred:
    """A staged payload that waits for its :class:`Pending` sample."""

    def __init__(self, build: Callable[[], dict]) -> None:
        self.build = build


class _Worker:
    """One thread, FIFO, with a bounded backlog."""

    def __init__(self) -> None:
        self.pool = concurrent.futures.ThreadPoolExecutor(
            1, thread_name_prefix="foldjet-host"
        )
        self.slots = threading.BoundedSemaphore(BACKLOG)

    def submit(self, fn: Callable[[], Any]) -> concurrent.futures.Future:
        self.slots.acquire()
        future = self.pool.submit(fn)
        future.add_done_callback(lambda _f: self.slots.release())
        return future

    def close(self) -> None:
        self.pool.shutdown(wait=True)


@contextlib.contextmanager
def overlapped_host_work() -> Iterator[None]:
    """Enter around an RFD4 run, once upstream's package can be imported."""
    from rfproteina import proteina  # noqa: PLC0415
    from rfproteina.metrics.utils import metrics_utils  # noqa: PLC0415

    model_class = proteina.Proteina
    pool_class = metrics_utils.MetricsPool
    original = (
        model_class._process_single_sample_to_atom_array,  # noqa: SLF001
        model_class._build_staged_payload,  # noqa: SLF001
        pool_class.submit_generated_structure,
    )
    convert, build, submit = original
    worker = _Worker()
    # looked up when called: a hand-off hook (``--mpnn``) wraps it after this context is
    # entered
    def stage(*args: Any) -> Any:
        return metrics_utils._stage_generated_structure(*args)  # noqa: SLF001

    def to_host(value: Any) -> Any:
        return value.detach().cpu() if hasattr(value, "detach") else value

    def process(self: Any, *args: Any, **kw: Any) -> Pending:
        # the copies wait for the card, as the call did; the rest runs beside it
        args = tuple(to_host(v) for v in args)
        kw = {k: to_host(v) for k, v in kw.items()}
        return Pending(worker.submit(lambda: convert(self, *args, **kw)))

    def staged(self: Any, sample: Any, *args: Any, **kw: Any) -> Any:
        if not isinstance(sample, Pending):
            return build(self, sample, *args, **kw)
        return Deferred(lambda: build(self, sample, *args, **kw))

    def submit_one(self: Any, design_key: Any, payload: Any, fallback_mm: Any) -> None:
        if not isinstance(payload, Deferred) or self._executor is not None:  # noqa: SLF001
            if isinstance(payload, Deferred):
                payload = payload.build()
            return submit(self, design_key, payload, fallback_mm)
        future = worker.submit(lambda: stage(payload.build(), fallback_mm))
        self._futures.append((design_key, future))  # noqa: SLF001
        return None

    model_class._process_single_sample_to_atom_array = process  # noqa: SLF001
    model_class._build_staged_payload = staged  # noqa: SLF001
    pool_class.submit_generated_structure = submit_one
    try:
        yield
    finally:
        worker.close()
        (
            model_class._process_single_sample_to_atom_array,  # noqa: SLF001
            model_class._build_staged_payload,  # noqa: SLF001
            pool_class.submit_generated_structure,
        ) = original
