"""Start a design command's file reads before anything else has loaded.

A hallucination command is serial at its start: import torch and the engine, read a
multi-gigabyte release, build the model, copy it to the device -- and the card waits
through all of it. The read is the one part that needs neither Python nor the GPU, so
it can run from the first line of the command, behind the imports.

Nothing here imports torch or does Python work in the thread: ``readinto`` releases
the GIL for the whole read, so the thread costs the imports nothing. What it leaves is
the file in the operating system's page cache, which is all a later ``torch.load``
(``mmap=True``) or ``open`` needs to be a memory copy instead of a disk read.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

__all__ = ["Prefetch", "prefetch"]

_CHUNK = 16 << 20


class Prefetch:
    """Reads ``paths`` into the page cache on a daemon thread; ``join`` waits."""

    def __init__(self, paths: list[str | os.PathLike[str]]) -> None:
        self.paths = [str(p) for p in paths]
        self.bytes = 0
        self.seconds = 0.0
        self._thread = threading.Thread(
            target=self._run, name="foldjet-prefetch", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        start = time.perf_counter()
        buf = bytearray(_CHUNK)
        for path in self.paths:
            try:
                with open(path, "rb", buffering=0) as handle:  # noqa: PTH123
                    while True:
                        got = handle.readinto(buf)
                        if not got:
                            break
                        self.bytes += got
            except OSError:
                continue  # a prefetch never fails a command: the real read says why
        self.seconds = time.perf_counter() - start

    def join(self) -> None:
        self._thread.join()

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()


def prefetch(*paths: str | os.PathLike[str]) -> Prefetch:
    """Begin reading the files that exist among ``paths``; returns at once."""
    return Prefetch([p for p in paths if Path(p).is_file()])
