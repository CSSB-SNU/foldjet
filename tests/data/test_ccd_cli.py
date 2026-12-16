"""`foldjet ccd download / prepare / verify` arguments, without network or a build."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from foldjet.data.ccd import prepare as cli

if TYPE_CHECKING:
    from pathlib import Path


class _Db:
    verified: list[Path] = []  # noqa: RUF012

    def __init__(self, root: Path) -> None:
        self.root = root

    def verify(self) -> None:
        _Db.verified.append(self.root)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    seen: dict[str, list] = {"download": [], "prepare": []}

    def download(cache: Path) -> tuple[Path, Path]:
        seen["download"].append(cache)
        return cache / "components.cif", cache / "components.cif.rdkit_mol.pkl"

    def build(components: Path, rdkit: Path, out: Path) -> None:
        seen["prepare"].append((components, rdkit, out))
        out.mkdir(parents=True)

    from foldjet.data.ccd import database

    monkeypatch.setattr(cli, "download_sources", download)
    monkeypatch.setattr(cli, "prepare", build)
    monkeypatch.setattr(database, "CCDDatabase", _Db)
    _Db.verified = []
    return seen


def test_download_fetches_next_to_the_database_prepares_and_verifies(calls, tmp_path):
    out = tmp_path / "ccd" / "preprocessed_CCD.lmdb"
    assert cli.main(["download", "--out", str(out)]) == 0
    assert calls["download"] == [out.parent / "sources"]
    assert calls["prepare"] == [
        (
            out.parent / "sources" / "components.cif",
            out.parent / "sources" / "components.cif.rdkit_mol.pkl",
            out,
        )
    ]
    assert _Db.verified == [out]


def test_download_of_an_existing_database_only_verifies(calls, tmp_path):
    out = tmp_path / "db"
    out.mkdir()
    assert cli.main(["download", "--out", str(out)]) == 0
    assert calls["download"] == []
    assert calls["prepare"] == []
    assert _Db.verified == [out]


def test_download_default_path_is_the_shared_database(calls, tmp_path):
    from foldjet.config import scoped_config

    with scoped_config({"paths.ccd_db": tmp_path / "shared.lmdb"}):
        assert cli.main(["download"]) == 0
    assert calls["prepare"][0][2] == tmp_path / "shared.lmdb"


def test_prepare_needs_both_sources(calls, tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["prepare", "--components", "c.cif", "--out", str(tmp_path / "x")])
    assert calls["prepare"] == []


def test_the_pins_are_the_manifest_sources():
    # the hashes every released FoldJet CCD database records as its `sources`
    assert cli.COMPONENTS[1].startswith("bb31ae5cf6c8bc66")
    assert cli.RDKIT[1].startswith("d1cfb71f5993a3eb")
