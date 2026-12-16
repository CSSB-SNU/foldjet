"""The result that is still being computed (CPU only; no upstream package needed)."""

from __future__ import annotations

import concurrent.futures
import threading

import pytest

from foldjet.design.rfd4.overlap import RESULT_KEYS, Pending


def _pending(release: threading.Event) -> Pending:
    pool = concurrent.futures.ThreadPoolExecutor(1)

    def real() -> dict:
        release.wait(5)
        return dict.fromkeys(RESULT_KEYS, 7)

    return Pending(pool.submit(real))


def test_callers_own_keys_never_wait() -> None:
    release = threading.Event()
    sample = _pending(release)
    sample["example_id"] = "d1"  # what format_sample_prots_to_atom_arrays does
    assert sample.get("example_id") == "d1"
    assert sample.get("reward") is None
    assert "reward" not in sample
    release.set()


def test_real_keys_wait_and_arrive() -> None:
    release = threading.Event()
    sample = _pending(release)
    sample["example_id"] = "d1"
    release.set()
    assert sample["generated_atom_array"] == 7
    assert sample.get("input_atom_array") == 7
    assert {*sample.keys()} == {*RESULT_KEYS, "example_id"}
    assert sample.copy()["example_id"] == "d1"
    assert len(sample) == len(RESULT_KEYS) + 1


def test_worker_error_reaches_the_reader() -> None:
    pool = concurrent.futures.ThreadPoolExecutor(1)

    def boom() -> dict:
        msg = "no atoms"
        raise ValueError(msg)

    sample = Pending(pool.submit(boom))
    with pytest.raises(ValueError, match="no atoms"):
        sample["generated_atom_array"]  # noqa: B018
