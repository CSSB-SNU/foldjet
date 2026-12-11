"""Every prediction entry point resolves its output directory the same way."""

from pathlib import Path

import pytest
import torch

import foldjet
from foldjet.models.io import paths
from foldjet.models.io.output import Decoded, write_output
from foldjet.models.io.request import Request
from foldjet.prediction import Prediction


@pytest.fixture
def cwd(tmp_path, monkeypatch):
    monkeypatch.delenv("FOLDJET_RUNS", raising=False)
    monkeypatch.delenv("FOLDFORGE_RUNS", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_relative_output_is_taken_from_the_current_directory(cwd):
    assert paths.run_directory("experiment") == cwd / "experiment"
    assert not (cwd / "experiment").exists()


def test_absolute_output_is_used_as_given(cwd, tmp_path):
    outside = tmp_path.parent / "anywhere" / "run"
    assert paths.run_directory(outside) == outside.resolve()


def test_default_goes_to_foldjet_out_by_target_name(cwd):
    assert paths.run_directory(name="1ubq") == cwd / "foldjet_out" / "1ubq"
    assert paths.run_directory(model="af3") == cwd / "foldjet_out" / "af3"


def test_default_never_reuses_a_directory_with_files(cwd):
    first = paths.run_directory(name="1ubq")
    first.mkdir(parents=True)
    assert paths.run_directory(name="1ubq") == first  # empty: reused
    (first / "1ubq.cif").write_text("data_1ubq\n")
    second = paths.run_directory(name="1ubq")
    assert second == first.with_name("1ubq_2")
    second.mkdir()
    (second / "x").write_text("")
    assert paths.run_directory(name="1ubq") == first.with_name("1ubq_3")


def test_foldjet_runs_moves_the_default_parent(cwd, tmp_path, monkeypatch):
    monkeypatch.setenv("FOLDJET_RUNS", str(tmp_path / "runs"))
    assert paths.run_directory(name="t") == tmp_path / "runs" / "t"


def test_request_and_writer_share_resolved_destination(cwd, tmp_path):
    request = Request(
        model="esmfold2",
        ccd_db=tmp_path,
        out=Path("case"),
        input=tmp_path / "input.json",
        checkpoint=tmp_path / "weights.pt",
        recycles=10,
        steps=200,
    )
    report = write_output(
        Decoded("target", Prediction(torch.zeros(1, 2, 3)), ["data_target\n"]),
        request.out,
        expected_samples=1,
    )
    assert request.out == cwd / "case"
    assert Path(report["prediction_cif"]).parent == request.out
    assert (request.out / "target.prediction.pt").is_file()


def test_module_entry_point_dispatches_like_the_console_script():
    """``python -m foldjet.cli`` must not exit 0 having run nothing.

    A module with no ``__main__`` guard is silent and successful, which reads
    as a fold that produced no output rather than a command that never ran.
    """
    source = (Path(foldjet.__file__).parent / "cli.py").read_text()
    assert 'if __name__ == "__main__":' in source
    assert "raise SystemExit(main())" in source
