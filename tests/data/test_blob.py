"""The lmdb blob reader is the format BioMol's ``dump_bytes`` writes."""

import numpy as np
import pytest

from foldjet.data.inputs.blob import load_bytes


def test_round_trip_with_biomol_writer() -> None:
    dump = pytest.importorskip("biomol.core.utils").to_bytes
    data = {
        "a": np.arange(12, dtype=np.int32).reshape(3, 4),
        "n": {"x": np.ones(3, dtype=np.float32), "s": "text"},
        "k": 5,
    }
    back = load_bytes(dump(data))
    assert back["k"] == 5 and back["n"]["s"] == "text"
    assert np.array_equal(back["a"], data["a"]) and back["a"].dtype == np.int32
    assert np.array_equal(back["n"]["x"], data["n"]["x"])
