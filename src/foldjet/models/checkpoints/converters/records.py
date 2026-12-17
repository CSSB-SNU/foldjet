"""The parameter blob a converter writes, through FoldJet's own record codec.

A converter builds a flat ``{"scope/.../name": array}`` mapping (:data:`Params`):
the text after the last ``/`` is the parameter name, everything before it the
scope. :func:`write_blob` writes it as one zstd stream of records
(:func:`foldjet.models.checkpoints.legacy.haiku.encode_record`): two ``__meta__``
records first, then every parameter in ``(scope, name)`` order, so the bytes of
a conversion are a function of its parameters alone.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

import contextlib
import hashlib
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import zstandard

from foldjet.models.checkpoints.legacy.haiku import (
    encode_record,
    open_for_reading,
    read_records,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    import torch

#: ``{"scope/.../name": array}``; the scope is everything before the last ``/``.
type Params = dict[str, Any]

#: Bumped when a converter changes what a parameter MEANS (not only its value),
#: so a blob and a loader that disagree fail loudly. Written as
#: ``__meta__/__convention__``. 1: the ESMFold2 residue alphabet is a
#: permutation of AF3's, not a shift.
BLOB_CONVENTION = 1

#: zstd level of every converted blob.
ZSTD_LEVEL = 10

_IDENTIFIER_BYTES = 64


def split_key(key: str) -> tuple[str, str]:
    """``"a/b/name"`` -> ``("a/b", "name")``."""
    scope, sep, name = key.rpartition("/")
    if not sep or not scope or not name:
        message = f"Parameter key {key!r} needs a scope and a name"
        raise ValueError(message)
    return scope, name


def identifier_record(name: str) -> np.ndarray:
    """Return the 64-byte ``__meta__/__identifier__`` value: ``name``, zero padded."""
    raw = name.encode("utf-8")[:_IDENTIFIER_BYTES]
    value = np.zeros(_IDENTIFIER_BYTES, dtype=np.uint8)
    value[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    return value


def check_live_siblings(params: Mapping[str, Any]) -> None:
    """Refuse a ``X`` / ``X_1`` scope pair where exactly one side is all zero.

    Haiku names the second instance of a module ``X_1``. Which of the two a
    forward pass creates is a property of the graph, not of the release, so a
    converter writes the real weights under both names; zeroing one of them
    asserts which one is read, and that assertion broke silently once already.
    """
    zero_sided = []
    for key, value in params.items():
        scope, name = split_key(key)
        if not scope.endswith("_1"):
            continue
        sibling = f"{scope[:-2]}/{name}"
        if sibling not in params:
            continue
        mine, theirs = np.asarray(value), np.asarray(params[sibling])
        if mine.shape == theirs.shape and (not mine.any()) != (not theirs.any()):
            zero_sided.append(sibling if mine.any() else key)
    if zero_sided:
        message = (
            "All-zero parameters whose X/X_1 sibling is not zero (write the real "
            "weights to both names): " + ", ".join(sorted(zero_sided))
        )
        raise ValueError(message)


def write_blob(
    path: Path,
    params: Mapping[str, Any],
    *,
    identifier: str | None = None,
    convention: int | None = BLOB_CONVENTION,
    dtype: Any = np.float32,
) -> Path:
    """Write ``params`` as a ``.bin.zst`` record stream and return ``path``.

    ``identifier`` defaults to the file's model stem (``protenix1`` for
    ``protenix1.bin.zst``); every array is stored as ``dtype``.
    """
    path = Path(path)
    check_live_siblings(params)
    ordered = sorted((*split_key(key), key) for key in params)
    if identifier is None:
        identifier = path.name.split(".")[0]
    meta = [("__meta__", "__identifier__", identifier_record(identifier))]
    if convention is not None:
        meta.append(
            ("__meta__", "__convention__", np.asarray([convention], dtype=np.int32))
        )

    def records() -> Iterator[tuple[str, str, np.ndarray]]:
        yield from meta
        for scope, name, key in ordered:
            yield scope, name, np.asarray(params[key], dtype=dtype)

    capture = _capture.get()
    if capture is not None:
        capture.take(path.name, records())
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        _compress(records(), handle)
    return path


def _compress(records: Iterable[tuple[str, str, np.ndarray]], handle: Any) -> None:
    compressor = zstandard.ZstdCompressor(level=ZSTD_LEVEL)
    with compressor.stream_writer(handle, closefd=False) as stream:
        for scope, name, value in records:
            stream.write(encode_record(scope, name, value))


class _HashSink:
    """A writable that keeps only the SHA-256 and the length of what it is given."""

    def __init__(self) -> None:
        self.digest = hashlib.sha256()
        self.size = 0

    def write(self, data: bytes) -> int:
        self.digest.update(data)
        self.size += len(data)
        return len(data)


class Capture:
    """A blob a converter produced without writing it.

    ``sha256`` and ``size`` are those of the file :func:`write_blob` would have
    written, so the pinned hash of a conversion is checked as before; ``params`` is
    what reading that file back would return.
    """

    def __init__(self) -> None:
        self.name = ""
        self.sha256 = ""
        self.size = 0
        self.params: dict[str, torch.Tensor] = {}

    def take(self, name: str, records: Iterable[tuple[str, str, np.ndarray]]) -> None:
        """Hash the blob's bytes and keep its records as tensors."""
        import torch  # noqa: PLC0415 - importing this module stays light

        def kept() -> Iterator[tuple[str, str, np.ndarray]]:
            for scope, record, value in records:
                # a copy: the release checkpoint the array may view can then be freed
                owned = np.array(value, order="C", copy=True)
                self.params[f"{scope}/{record}"] = torch.from_numpy(owned)
                yield scope, record, value

        sink = _HashSink()
        _compress(kept(), sink)
        self.name, self.sha256, self.size = name, sink.digest.hexdigest(), sink.size


_capture: ContextVar[Capture | None] = ContextVar("_capture", default=None)


@contextlib.contextmanager
def capture_blob() -> Iterator[Capture]:
    """Within the context, :func:`write_blob` fills the yielded Capture, no file."""
    capture = Capture()
    token = _capture.set(capture)
    try:
        yield capture
    finally:
        _capture.reset(token)


def iter_blob(path: Path) -> Iterator[tuple[str, str, torch.Tensor]]:
    """Stream ``(scope, name, tensor)`` from a ``.bin`` / ``.bin.zst`` blob."""
    path = Path(path)
    with open_for_reading([path], is_compressed=path.suffix == ".zst") as stream:
        yield from read_records(stream)
