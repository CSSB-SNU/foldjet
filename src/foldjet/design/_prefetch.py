"""Read the structure in a forked helper while the parent opens the card and loads the checkpoint.

The structure read is 0.09 s of Python on the RTX 5090 and 0.30 s on the A5000, and the work beside it (the CUDA
context, importing the engine, the checkpoint) is about the same size. Threads cannot overlap them (all of it holds the
GIL; see ``_warm_the_card``), and a freshly started interpreter cannot either (it re-imports torch, 0.5 to 1.4 s). A
``fork`` made after ``import torch`` and BEFORE the CUDA context exists has neither problem: it shares the modules the
parent already imported, has a GIL of its own, and never touches the card.

Rules that make it safe:

* it forks only while no CUDA context exists and no thread was started by this process (the caller starts the helper
  first); otherwise, and wherever ``fork`` does not exist, :func:`start` returns a plain in-process read;
* the child sends the pickled ``Structure`` back through a pipe and ends with ``os._exit`` (no ``atexit`` handler, no
  flush of the parent's buffers);
* any failure of the child -- including a file that does not parse -- makes the parent read the file itself, so the
  error a user sees is the parent's own, raised from the same call as before.
"""

from __future__ import annotations

import contextlib
import os
import pickle
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from foldjet.design.structure import Structure


def start(path: str | Path) -> Callable[[], Structure]:
    """Begin reading ``path``; the returned callable yields the Structure (waiting for the helper if needed)."""
    from foldjet.design.structure import read_structure

    def in_process() -> Structure:
        return read_structure(path)

    if not hasattr(os, "fork"):
        return in_process
    import threading

    import torch

    if threading.active_count() > 1 or torch.cuda.is_initialized():
        return in_process
    try:
        read_end, write_end = os.pipe()
        pid = os.fork()
    except OSError:
        return in_process
    if pid == 0:  # the helper: read, send, leave
        status = 1
        try:
            os.close(read_end)
            payload = pickle.dumps(
                read_structure(path), protocol=pickle.HIGHEST_PROTOCOL
            )
            with os.fdopen(write_end, "wb") as sink:
                sink.write(payload)
            status = 0
        except BaseException:  # noqa: BLE001  (the parent re-reads and raises its own error)
            status = 1
        finally:
            os._exit(status)
    os.close(write_end)

    def collect() -> Structure:
        with os.fdopen(read_end, "rb") as source:
            payload = source.read()
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)
        if not payload:
            return in_process()
        try:
            return pickle.loads(payload)  # noqa: S301  (our own child's bytes)
        except Exception:  # noqa: BLE001
            return in_process()

    return collect
