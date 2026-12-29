"""A dropped connection does not turn the CCD download into a local build."""

from __future__ import annotations

import urllib.error
from typing import TYPE_CHECKING

import pytest

from foldjet.data.ccd import prebuilt, prepare

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("errors", "calls", "installed"),
    [
        ([urllib.error.URLError(ConnectionResetError())], 2, True),
        ([ConnectionResetError(), TimeoutError()], 3, True),
        ([ConnectionResetError()] * 3, 3, False),
        ([urllib.error.HTTPError("u", 404, "gone", {}, None)], 1, False),
    ],
)
def test_prebuilt_download_retries(tmp_path, monkeypatch, errors, calls, installed):
    pending = list(errors)
    made = []

    def fetch(cache, _report) -> Path:
        made.append(cache)
        if pending:
            raise pending.pop(0)
        return cache / "archive"

    monkeypatch.setattr(prebuilt, "published", lambda: True)
    monkeypatch.setattr(prebuilt, "fetch", fetch)
    monkeypatch.setattr(prebuilt, "install", lambda *_: None)
    monkeypatch.setattr(prepare.time, "sleep", lambda _: None)
    assert prepare._install_prebuilt(tmp_path, tmp_path / "out") is installed
    assert len(made) == calls
