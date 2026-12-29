"""`foldjet ccd download / prepare / verify / pack`, without network."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from foldjet.data.ccd import CCDDatabase, prebuilt
from foldjet.data.ccd import prepare as cli
from foldjet.data.ccd.build import prepare as build_database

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

    def download(cache: Path) -> Path:
        seen["download"].append(cache)
        return cache / "components.cif"

    def build(components: Path, out: Path) -> None:
        seen["prepare"].append((components, out))
        out.mkdir(parents=True)

    from foldjet.data.ccd import database

    monkeypatch.setattr(cli, "download_components", download)
    monkeypatch.setattr(cli, "prepare", build)
    monkeypatch.setattr(database, "CCDDatabase", _Db)
    monkeypatch.setattr(prebuilt, "published", lambda: False)
    _Db.verified = []
    return seen


def test_download_without_a_prebuilt_builds_next_to_the_database(calls, tmp_path):
    out = tmp_path / "ccd" / "preprocessed_CCD.lmdb"
    assert cli.main(["download", "--out", str(out)]) == 0
    assert calls["download"] == [out.parent / "sources"]
    assert calls["prepare"] == [(out.parent / "sources" / "components.cif", out)]
    assert _Db.verified == [out]


def test_download_installs_the_pinned_prebuilt(calls, tmp_path, monkeypatch):
    fetched = []

    def fetch(cache: Path, _report: object) -> Path:
        fetched.append(cache)
        return cache / "archive"

    monkeypatch.setattr(prebuilt, "published", lambda: True)
    monkeypatch.setattr(prebuilt, "fetch", fetch)
    monkeypatch.setattr(prebuilt, "install", lambda _archive, out: out.mkdir())
    out = tmp_path / "db"
    assert cli.main(["download", "--out", str(out)]) == 0
    assert fetched == [tmp_path / "sources"]
    assert calls["download"] == []
    assert calls["prepare"] == []
    assert _Db.verified == [out]


@pytest.mark.parametrize("error", [OSError("offline"), ValueError("bad archive")])
def test_download_builds_when_the_prebuilt_fails(calls, tmp_path, monkeypatch, error):
    def fetch(_cache: Path, _report: object) -> Path:
        raise error

    monkeypatch.setattr(prebuilt, "published", lambda: True)
    monkeypatch.setattr(prebuilt, "fetch", fetch)
    out = tmp_path / "db"
    assert cli.main(["download", "--out", str(out)]) == 0
    assert len(calls["prepare"]) == 1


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
    assert calls["prepare"][0][1] == tmp_path / "shared.lmdb"


def test_prepare_needs_components(calls, tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["prepare", "--out", str(tmp_path / "x")])
    assert calls["prepare"] == []


def test_the_pin_is_the_manifest_source():
    # the hash every released FoldJet CCD database records as its source
    assert cli.COMPONENTS[1].startswith("bb31ae5cf6c8bc66")


_COMPONENTS = """data_ZN
#
_chem_comp.id ZN
_chem_comp.name
;ZINC
 ION

;
_chem_comp.type NON-POLYMER
_chem_comp.formula Zn
#
_chem_comp_atom.atom_id ZN
_chem_comp_atom.type_symbol ZN
_chem_comp_atom.charge 2
#
data_NAG
#
_chem_comp.id NAG
_chem_comp.name "N-acetylglucosamine"
_chem_comp.type "D-saccharide, beta linking"
_chem_comp.formula "C8 H15 N O6"
#
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
C1 C
O1 O
H1 H
#
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 O1 SING
C1 H1 SING
#
"""


def test_build_pack_install_round_trip(tmp_path):
    components = tmp_path / "components.cif"
    components.write_text(_COMPONENTS)
    build_database(components, tmp_path / "built")
    archive = tmp_path / "ccd.zst"
    assert (
        cli.main(["pack", "--ccd-db", str(tmp_path / "built"), "--out", str(archive)])
        == 0
    )
    installed = tmp_path / "installed"
    assert (
        cli.main(["download", "--archive", str(archive), "--out", str(installed)]) == 0
    )

    built, copy = CCDDatabase(tmp_path / "built"), CCDDatabase(installed)
    assert list(copy.lookup) == list(built.lookup) == ["NAG", "ZN"]
    for code in built.lookup:
        assert copy.component_records[code] == built.component_records[code]
    assert copy.chemical_component_sets == built.chemical_component_sets
    assert copy.chemical_component_sets["glycans_linking"] == {"NAG"}
    assert copy.manifest["sources"] == built.manifest["sources"]
    assert list(copy.lookup["NAG"].atom_ids) == ["C1", "O1"]
    # the featuriser reads the text field as parsed, the stored fields stripped
    assert copy.component_records["ZN"]["_chem_comp.name"] == ["ZINC\n ION\n"]
    stored = copy.lookup.ccdmol("ZN").metadata["ccd_cif"]
    assert stored["_chem_comp.name"] == ["ZINC\nION"]


def test_a_damaged_archive_leaves_no_database(tmp_path):
    components = tmp_path / "components.cif"
    components.write_text(_COMPONENTS)
    build_database(components, tmp_path / "built")
    archive = tmp_path / "ccd.zst"
    prebuilt.pack(tmp_path / "built", archive, level=3)
    archive.write_bytes(archive.read_bytes()[:-20])
    with pytest.raises(Exception):  # noqa: B017, PT011 - zstd or truncation error
        prebuilt.install(archive, tmp_path / "out" / "db")
    out = tmp_path / "out"
    assert not out.exists() or list(out.iterdir()) == []


def test_unknown_schema_is_refused_with_the_fix(tmp_path):
    (tmp_path / "manifest.json").write_text('{"schema": "miniworld.ccd.biomol.v99"}')
    with pytest.raises(ValueError, match="foldjet ccd download"):
        CCDDatabase(tmp_path)
