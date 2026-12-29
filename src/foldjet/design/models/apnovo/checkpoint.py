"""Read AlphaProtein Novo's generator checkpoint (``generator.bin.zst``) into plain numpy arrays -- no JAX, Flax, Haiku or ``alphafold3``.

The container is a stream of records ``(scope, name, dtype, shape, bytes)`` (little-endian: ``5 x int32`` header = lengths of scope, name, dtype,
number of dimensions, data; then the four strings' bytes, the shape as int32s, the data), zstd-compressed, optionally split over shards
``*.bin.zst.0``, ``*.bin.zst.1``, ... A parameter's key is ``scope + "/" + name`` -- the Flax scope path the model's parameter names use
(:func:`foldjet_engine.modules.apnovo.flax_names`). FoldJet never downloads, copies or ships the file: the user obtains it from Google under its
terms (``foldjet design generate apnovo`` prints them and requires ``--accept-apn-terms``).
"""

from __future__ import annotations

import io
import re
import struct
from collections.abc import Iterator
from pathlib import Path

import numpy as np

_HEADER = struct.Struct("<5i")


def select_files(model_dir: str | Path) -> tuple[list[Path], bool]:
    """The model files of a directory (``*.bin.zst`` shards or a single ``*.bin``) and whether they are zstd-compressed."""
    root = Path(model_dir)
    files = [p for p in root.iterdir() if p.is_file()] if root.is_dir() else []
    for pattern, compressed in (
        (r"(?P<m>.*)\.[0-9]+\.bin\.zst$", True),
        (r"(?P<m>.*)\.bin\.zst\.[0-9]+$", True),
        (r"(?P<m>.*)\.[0-9]+\.bin$", False),
        (r"(?P<m>.*)\.bin\.[0-9]+$", False),
        (r"(?P<m>.*)\.bin\.zst$", True),
        (r"(?P<m>.*)\.bin$", False),
    ):
        models: dict[str, list[Path]] = {}
        for p in files:
            if m := re.fullmatch(pattern, p.name):
                models.setdefault(m.group("m"), []).append(p)
        if models:
            if len(models) > 1:
                message = f"several models in {root}: {sorted(models)}"
                raise RuntimeError(message)
            ((_, found),) = models.items()
            return sorted(
                found, key=lambda p: [int(n) for n in re.findall(r"\d+", p.name)] or [0]
            ), compressed
    message = f"no .bin / .bin.zst model file in {root}"
    raise FileNotFoundError(message)


def read_records(stream: io.BufferedIOBase) -> Iterator[tuple[str, str, np.ndarray]]:
    """``(scope, name, array)`` for every record of a decompressed stream."""
    while header := stream.read(_HEADER.size):
        if len(header) < _HEADER.size:
            message = "truncated record header"
            raise ValueError(message)
        ns, nn_, nd, ndim, nbytes = _HEADER.unpack(header)
        body = stream.read(ns + nn_ + nd + 4 * ndim + nbytes)
        if len(body) < ns + nn_ + nd + 4 * ndim + nbytes:
            message = "truncated record"
            raise ValueError(message)
        scope = body[:ns].decode()
        name = body[ns : ns + nn_].decode()
        dtype = body[ns + nn_ : ns + nn_ + nd].decode()
        shape = struct.unpack_from(f"<{ndim}i", body, ns + nn_ + nd)
        data = body[len(body) - nbytes :]
        if dtype == "bfloat16":  # numpy has no bfloat16: widen to float32 (exact)
            wide = (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(
                np.float32
            )
            yield scope, name, wide.reshape(shape)
        else:
            yield scope, name, np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape)


def read_checkpoint(model_dir: str | Path) -> dict[str, np.ndarray]:
    """``{"scope/name": array}`` of a model directory (the ``zstandard`` package decompresses; it is the only extra import)."""
    files, compressed = select_files(model_dir)
    out: dict[str, np.ndarray] = {}

    class _Concat(io.RawIOBase):
        def __init__(self) -> None:
            self.handles = [p.open("rb") for p in files]
            self.i = 0

        def readable(self) -> bool:
            return True

        def readinto(self, b) -> int:
            while self.i < len(self.handles):
                n = self.handles[self.i].readinto(b)
                if n:
                    return n
                self.i += 1
            return 0

        def close(self) -> None:
            for h in self.handles:
                h.close()
            super().close()

    raw = _Concat()
    try:
        buffered = io.BufferedReader(raw, buffer_size=1 << 22)
        if compressed:
            try:
                import zstandard
            except ImportError as error:
                message = "reading generator.bin.zst needs the zstandard package (pip install zstandard)"
                raise ImportError(message) from error

            stream = zstandard.ZstdDecompressor().stream_reader(buffered)
        else:
            stream = buffered
        for scope, name, array in read_records(stream):
            out[f"{scope}/{name}"] = array.copy()
    finally:
        raw.close()
    if not out:
        message = f"no parameters in {model_dir}"
        raise FileNotFoundError(message)
    # Flax saves under an optional ``params`` root
    return {(k.removeprefix("params/")): v for k, v in out.items()}


def write_checkpoint(flat: dict[str, np.ndarray], path: str | Path) -> None:
    """The inverse (zstd stream), for tests and for converting a random-initialised parameter set -- never used on real weights."""
    import zstandard

    buf = io.BytesIO()
    for key, arr in flat.items():
        scope, name = key.rsplit("/", 1)
        a = np.ascontiguousarray(arr)
        sb, nb, db = scope.encode(), name.encode(), str(a.dtype).encode()
        buf.write(
            _HEADER.pack(len(sb), len(nb), len(db), a.ndim, a.nbytes)
            + sb
            + nb
            + db
            + struct.pack(f"<{a.ndim}i", *a.shape)
            + a.tobytes()
        )
    Path(path).write_bytes(zstandard.ZstdCompressor(level=3).compress(buf.getvalue()))
