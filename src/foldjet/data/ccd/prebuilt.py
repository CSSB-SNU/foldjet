# Heavy dependencies load only when an archive is read or written.
# ruff: noqa: PLC0415
"""The prebuilt CCD database download.

The LMDB stores each record zstd-compressed on its own, which hardly compresses
again, so the download carries the *uncompressed* records in one zstd stream and
installation compresses them back into an LMDB (seconds). Layout of the
decompressed stream: an 8-byte little-endian header length, a JSON header
(manifest fields, CCD codes and record lengths), then the records in that order.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from foldjet.data.ccd.build import SERIALIZATION, staged, write_database
from foldjet.data.ccd.lmdb_store import SCHEMA

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

#: Hugging Face dataset holding the prebuilt database. Until REVISION, SHA256 and
#: SIZE are all set, FoldJet builds the database locally from components.cif.
REPO = "PSK1123/foldjet-ccd"
FILENAME = "foldjet-ccd-v2.zst"
REVISION: str | None = "cbea6652f8b13fc7d18cfc3ffa8fa64ad2f0eb7c"
SHA256: str | None = "a71127ac7018782d38e8f2ba32e67295143faea6548ce617e3aef1bd75737a08"
SIZE: int | None = 90858996

#: Window of the stream (2**27 = 128 MiB), the largest zstd decoders accept by default.
_WINDOW_LOG = 27


def published() -> bool:
    """Whether a prebuilt database is pinned."""
    return bool(REVISION and SHA256 and SIZE)


def fetch(cache: Path, report: Callable[[str], None]) -> Path:
    """Fetch (or reuse) the pinned archive under ``cache``, checked."""
    from foldjet.models.checkpoints.download import Artifact, _fetch

    if not (REVISION and SHA256 and SIZE):
        message = "No prebuilt CCD database is pinned"
        raise RuntimeError(message)
    artifact = Artifact(
        name=FILENAME,
        sha256=SHA256,
        size=SIZE,
        url=f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILENAME}",
    )
    return _fetch(artifact, cache, report)


def pack(database: Path, archive: Path, *, level: int = 19) -> None:
    """Write the download archive of a prepared database."""
    import lmdb
    import zstandard

    from foldjet.data.ccd.database import CCDDatabase

    source = CCDDatabase(database)
    source.verify()
    if source.manifest["schema"] != SCHEMA:
        message = f"Only a {SCHEMA} database can be packed; rebuild {database}"
        raise ValueError(message)
    decompressor = zstandard.ZstdDecompressor()
    env = lmdb.open(str(source.root), readonly=True, lock=False, readahead=False)
    archive = Path(archive)
    descriptor, name = tempfile.mkstemp(prefix=archive.name + ".", dir=archive.parent)
    try:
        with env.begin() as txn, os.fdopen(descriptor, "wb") as handle:
            keys, lengths = [], []
            for key, value in txn.cursor():
                keys.append(bytes(key).decode())
                lengths.append(zstandard.frame_content_size(value))
            header = json.dumps(
                {
                    "schema": SCHEMA,
                    "serialization": SERIALIZATION,
                    "sources": source.manifest["sources"],
                    "chemical_component_sets": source.manifest[
                        "chemical_component_sets"
                    ],
                    "keys": keys,
                    "lengths": lengths,
                },
                separators=(",", ":"),
            ).encode()
            parameters = zstandard.ZstdCompressionParameters.from_level(
                level,
                window_log=_WINDOW_LOG,
                enable_ldm=True,
                write_checksum=True,
                threads=os.cpu_count() or 1,
            )
            compressor = zstandard.ZstdCompressor(compression_params=parameters)
            with compressor.stream_writer(handle, closefd=False) as out:
                out.write(len(header).to_bytes(8, "little"))
                out.write(header)
                for _, value in txn.cursor():
                    out.write(decompressor.decompress(value))
        Path(name).chmod(0o644)
        Path(name).replace(archive)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    finally:
        env.close()


def _read(stream: BinaryIO, size: int) -> bytes:
    parts = []
    while size:
        chunk = stream.read(size)
        if not chunk:
            message = "The CCD archive is truncated"
            raise ValueError(message)
        parts.append(chunk)
        size -= len(chunk)
    return b"".join(parts)


def install(archive: Path, destination: Path) -> None:
    """Create the database at ``destination`` from a download archive, atomically."""
    import zstandard

    destination = Path(destination).expanduser().resolve()
    compressor = zstandard.ZstdCompressor(level=6, write_content_size=True)
    with (
        Path(archive).open("rb") as handle,
        zstandard.ZstdDecompressor().stream_reader(handle) as stream,
    ):
        header: dict[str, Any] = json.loads(
            _read(stream, int.from_bytes(_read(stream, 8), "little"))
        )
        if header["schema"] != SCHEMA or header["serialization"] != SERIALIZATION:
            message = f"Unsupported CCD archive: {header['schema']}"
            raise ValueError(message)

        def records() -> Iterator[tuple[str, bytes]]:
            for key, length in zip(header["keys"], header["lengths"], strict=True):
                yield key, compressor.compress(_read(stream, length))
            if stream.read(1):
                message = "The CCD archive has trailing data"
                raise ValueError(message)

        with staged(destination) as temporary:
            write_database(
                temporary,
                records(),
                entries=len(header["keys"]),
                sources=header["sources"],
                component_sets=header["chemical_component_sets"],
            )
