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

__all__ = ["Prefetch", "ReadError", "Readahead", "prefetch", "read_backbone", "start"]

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
                with open(path, "rb", buffering=0) as handle:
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


# ---- Forked backbone structure reader (formerly _prefetch.py) ----

import contextlib
import pickle
import signal
import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from foldjet.models.design.shared.structure import Structure


def read_backbone(path: str | Path) -> Structure:
    """THE function every backbone is read through (single call, helpers, fallbacks).

    Kept as the one place the structure reader is named, so a native reader can replace
    ``read_structure`` here without touching the batching or the commands.
    """
    from foldjet.models.design.shared.structure import read_structure

    return read_structure(path)


def start(path: str | Path) -> Callable[[], Structure]:
    """Begin reading ``path``; the returned callable yields the Structure (waiting for the helper if needed)."""
    read_structure = read_backbone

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


# ---------------------------------------------------------------------------------------------------------------------
# Many backbones: the same fork, a few helpers, the reads running ahead of the card.
# ---------------------------------------------------------------------------------------------------------------------


class ReadError(Exception):
    """A backbone that could not be read; the message is the reader's own."""


_HEADER = struct.Struct("<Q")
#: Bytes a helper's pipe may hold before the helper waits for the parent (Linux only).
_PIPE_BYTES = 4 << 20


def _pipe_bytes() -> int:
    """The pipe size to ask for: :data:`_PIPE_BYTES`, but never above what the kernel allows an
    unprivileged process (``fs.pipe-max-size``, 1 MB by default; asking for more fails and
    leaves the 64 KB pipe, where a helper blocks on every structure).
    """
    try:
        with open("/proc/sys/fs/pipe-max-size") as limit:
            return min(_PIPE_BYTES, int(limit.read()))
    except (OSError, ValueError):
        return 1 << 20


def _send(sink: int, message: object) -> None:
    payload = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    view = memoryview(_HEADER.pack(len(payload)) + payload)
    while view:
        view = view[os.write(sink, view) :]


def _receive(source: int) -> object | None:
    def exactly(count: int) -> bytes | None:
        chunks: list[bytes] = []
        while count:
            piece = os.read(source, min(count, 1 << 20))
            if not piece:
                return None
            chunks.append(piece)
            count -= len(piece)
        return b"".join(chunks)

    head = exactly(_HEADER.size)
    if head is None:
        return None
    body = exactly(_HEADER.unpack(head)[0])
    return None if body is None else pickle.loads(body)  # noqa: S301  (our own child's bytes)


class Readahead:
    """Read ``paths`` in order through forked helpers that run ahead of the consumer.

    Helper ``w`` of ``workers`` reads ``paths[w::workers]`` and writes each Structure into
    its own pipe, so up to ``workers`` reads proceed while the parent works on the card
    and the pipes (a few MB each) hold the finished ones: a bounded read-ahead without a
    thread in the parent. Iterating yields ``(index, structure_or_ReadError)`` in input
    order; a file that does not parse is a ReadError for that file and the rest go on.

    The helpers are forked only while no CUDA context and no thread exists (construct this
    first, as :func:`start` does); otherwise, and without ``fork``, the same iteration
    reads each file in the parent when it is asked for.
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        workers: int = 2,
        prepare: Callable[[int, Structure], None] | None = None,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        self._prepare = prepare
        self._pipes: list[int] = []
        self._pids: list[int] = []
        workers = max(1, min(workers, len(self.paths)))
        if not self.paths or not self._can_fork():
            return
        try:
            for w in range(workers):
                read_end, write_end = os.pipe()
                with contextlib.suppress(OSError, AttributeError, ImportError):
                    import fcntl

                    fcntl.fcntl(
                        write_end, getattr(fcntl, "F_SETPIPE_SZ", 1031), _pipe_bytes()
                    )
                pid = os.fork()
                if pid == 0:  # a helper: read its share, send, leave
                    self._helper(w, workers, read_end, write_end)
                os.close(write_end)
                self._pipes.append(read_end)
                self._pids.append(pid)
        except OSError:
            self.close()

    def _helper(self, w: int, workers: int, read_end: int, write_end: int) -> None:
        status = 1
        try:
            for fd in (*self._pipes, read_end):
                os.close(fd)
            for index in range(w, len(self.paths), workers):
                try:
                    _send(write_end, ("ok", self._read(index)))
                except Exception as error:  # noqa: BLE001  (reported per file)
                    _send(write_end, ("error", f"{type(error).__name__}: {error}"))
            status = 0
        except BaseException:  # noqa: BLE001, S110  (the parent notices a short pipe)
            pass
        finally:
            os._exit(status)

    def _read(self, index: int) -> Structure:
        structure = read_backbone(self.paths[index])
        if self._prepare is not None:
            self._prepare(
                index, structure
            )  # per-backbone host work done in the helper, not the parent
        return structure

    @staticmethod
    def _can_fork() -> bool:
        if not hasattr(os, "fork"):
            return False
        import threading

        import torch

        return threading.active_count() == 1 and not torch.cuda.is_initialized()

    @property
    def forked(self) -> bool:
        """True while helpers do the reading."""
        return bool(self._pids)

    def __iter__(self) -> Iterator[tuple[int, Structure | ReadError]]:
        try:
            for index, _path in enumerate(self.paths):
                message = None
                if self._pipes:
                    message = _receive(self._pipes[index % len(self._pipes)])
                if message is None:  # no helper, or a helper that died: read it here
                    try:
                        yield index, self._read(index)
                    except Exception as error:  # noqa: BLE001
                        yield index, ReadError(f"{type(error).__name__}: {error}")
                elif message[0] == "ok":
                    yield index, message[1]
                else:
                    yield index, ReadError(message[1])
        finally:
            self.close()

    def close(self) -> None:
        """End the helpers (idempotent)."""
        for fd in self._pipes:
            with contextlib.suppress(OSError):
                os.close(fd)
        for pid in self._pids:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
            with contextlib.suppress(ChildProcessError, OSError):
                os.waitpid(pid, 0)
        self._pipes, self._pids = [], []
