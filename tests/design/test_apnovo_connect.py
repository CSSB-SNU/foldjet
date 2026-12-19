"""AlphaProtein Novo connect: the terms gate and the command line; nothing of upstream is imported."""

from __future__ import annotations

import io
import sys

import pytest

from foldjet.design import apnovo
import importlib

apn_run = importlib.import_module("foldjet.design.apnovo.run")


def test_refuses_without_flag_and_prints_terms() -> None:
    stream = io.StringIO()
    with pytest.raises(apnovo.ApnovoError, match="--accept-apn-terms"):
        apn_run.check_acknowledged(False, stream=stream)
    assert "non-commercial" in stream.getvalue()
    assert "WEIGHTS_TERMS_OF_USE" in stream.getvalue()


def test_terms_shown_even_when_accepted() -> None:
    stream = io.StringIO()
    apn_run.check_acknowledged(True, stream=stream)
    assert "must not publish or share the parameters" in stream.getvalue().replace("\n  ", " ")


def test_environment_never_accepts(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    for name in ("FOLDJET_APN_TERMS_ACCEPTED", "APN_ACCEPT_TERMS", "ACCEPT_APN_TERMS"):
        monkeypatch.setenv(name, "1")
    with pytest.raises(apnovo.ApnovoError):
        apnovo.run(manifest=tmp_path / "m.json", out=tmp_path, accepted=False)


def test_locate_needs_checkout_and_python(tmp_path) -> None:
    with pytest.raises(apnovo.ApnovoError, match="--apn-dir"):
        apn_run.locate(tmp_path, tmp_path / "py")
    (tmp_path / "run_pipeline.py").write_text("")
    with pytest.raises(apnovo.ApnovoError, match="--apn-python"):
        apn_run.locate(tmp_path, tmp_path / "missing")
    py = tmp_path / "py"
    py.write_text("")
    assert apn_run.locate(tmp_path, py) == (tmp_path, py)


def test_command_is_upstreams_own(tmp_path) -> None:
    cmd = apnovo.build_command(tmp_path, tmp_path / "py", tmp_path / "m.json", tmp_path / "o", ("--noresume",))
    assert cmd[1].endswith("run_pipeline.py")
    assert cmd[2:] == [f"--manifest={tmp_path / 'm.json'}", f"--output_dir={tmp_path / 'o'}", "--noresume"]


def test_nothing_of_upstream_is_imported() -> None:
    assert not {"jax", "alphafold3", "alphaprotein_novo"} & set(sys.modules)
