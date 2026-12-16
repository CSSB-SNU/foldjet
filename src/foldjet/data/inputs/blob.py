"""Reader of the arrays-in-a-dict blobs the lmdb input databases store (zstd + a JSON header + ``.npy`` payloads).

FoldJet's own copy of the format's reader: the databases were written by BioMol's ``dump_bytes``, but nothing in a runtime path
imports BioMol for it. Layout: zstd stream of ``[8-byte little-endian header length][JSON header][payload]``; the header holds
``template`` (the dict with array leaves replaced by a key) and ``arrays`` (key -> byte length, in payload order).
"""

from __future__ import annotations

import json
from io import BytesIO
from typing import Any

import numpy as np
from zstandard import ZstdDecompressor


def load_bytes(byte_data: bytes) -> dict[str, Any]:
    """The dictionary a blob holds (arrays as numpy arrays, no pickle)."""
    with ZstdDecompressor().stream_reader(BytesIO(byte_data)) as reader:
        raw = reader.read()
    header_length = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + header_length].decode("utf-8"))
    payload = memoryview(raw)[8 + header_length :]
    flat: dict[str, memoryview] = {}
    offset = 0
    for key, length in header["arrays"].items():
        flat[key] = payload[offset : offset + length]
        offset += length

    def rebuild(template: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in template.items():
            if isinstance(value, str) and value in flat:
                out[key] = np.load(BytesIO(flat[value]), allow_pickle=False)
            elif isinstance(value, dict):
                out[key] = rebuild(value)
            else:
                out[key] = value
        return out

    return rebuild(header["template"])
