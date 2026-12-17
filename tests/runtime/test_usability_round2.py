"""Second usability round: locks, early validation, library errors, batch, help."""

from __future__ import annotations

import fcntl
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
from click.testing import CliRunner

from foldjet.cli import app
from foldjet.errors import FoldJetError, InputError, InputWarning, WeightsNotFoundError
from foldjet.models.checkpoints import download

if TYPE_CHECKING:
    from pathlib import Path


def test_waiting_for_the_weights_lock_is_announced(tmp_path: Path) -> None:
    cache = tmp_path / ".weights"
    cache.mkdir()
    holder = (cache / "provision.lock").open("a")
    fcntl.flock(holder, fcntl.LOCK_EX)
    messages: list[str] = []

    def release() -> None:
        time.sleep(0.8)
        fcntl.flock(holder, fcntl.LOCK_UN)

    thread = threading.Thread(target=release)
    thread.start()
    with download._locked(cache, messages.append, interval=0.3):
        pass
    thread.join()
    holder.close()
    assert "another foldjet process is installing weights" in messages[0]
    assert str(tmp_path) in messages[0]
    assert any("elapsed" in message for message in messages[1:])


def test_a_free_lock_is_silent(tmp_path: Path) -> None:
    messages: list[str] = []
    with download._locked(tmp_path / ".weights", messages.append):
        pass
    assert messages == []


def test_installed_models_do_not_take_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(download, "install_state", lambda *_: "yes")
    monkeypatch.setattr(
        download, "_locked", lambda *_, **__: pytest.fail("took the lock")
    )
    said: list[str] = []
    (result,) = download.download_weights(["boltz2"], root=tmp_path, report=said.append)
    assert result.installed
    assert "already installed" in said[0]


def test_install_state_tells_a_half_downloaded_model(tmp_path: Path) -> None:
    assert download.install_state("chai1", tmp_path) == "no"
    native = download.native_path("chai1", tmp_path)
    native.parent.mkdir(parents=True)
    native.write_bytes(b"x")
    assert download.install_state("chai1", tmp_path) == "partial"


def test_weights_list_shows_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOLDJET_CHECKPOINT_DIR", str(tmp_path))
    native = download.native_path("chai1", tmp_path)
    native.parent.mkdir(parents=True)
    native.write_bytes(b"x")
    result = CliRunner().invoke(app, ["weights", "list"], terminal_width=200)
    assert result.exit_code == 0, result.output
    assert "partial" in result.output


def test_weights_help_comes_from_the_catalog() -> None:
    result = CliRunner().invoke(app, ["weights", "--help"])
    for model in download.catalog()["models"]:
        assert model in result.output


def test_dry_run_says_already_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(download, "install_state", lambda *_: "yes")
    result = CliRunner().invoke(
        app, ["weights", "download", "boltz2", "--dry-run", "--root", str(tmp_path)]
    )
    assert "boltz2: already installed" in result.output


def test_dry_run_prints_the_download_size_per_model(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["weights", "download", "boltz2", "--dry-run", "--root", str(tmp_path)]
    )
    assert "  download: " in result.output
    assert " GB" in result.output


def test_register_names_the_model_of_another_known_file() -> None:
    spec = download.catalog()["models"]["af3"]
    assert download._file_of(spec["files"][0]["sha256"]) == "af3"
    assert download._file_of("0" * 64) is None


def test_ccd_help_is_click_style() -> None:
    result = CliRunner().invoke(app, ["ccd", "--help"])
    assert result.exit_code == 0
    assert "Usage:" in result.output
    assert "ccd [OPTIONS]" in result.output
    assert "--archive" in result.output
    assert "usage:" not in result.output


def test_a_header_that_is_not_a_chain_id_is_a_label() -> None:
    from foldjet.query import from_fasta

    with pytest.warns(InputWarning, match="not a chain id"):
        payload = from_fasta(">A|protein\nMQIF\n>ATP_lig|ccd\nATP\n", name="x")
    ids = [next(iter(chain.values()))["id"] for chain in payload["sequences"]]
    assert ids == ["A", "B"]


def test_a_chain_id_error_says_how_to_fix_it() -> None:
    from foldjet.query import _check_record

    with pytest.raises(InputError, match=r">A\|ccd"):
        _check_record("1|ccd", "ccd", "ATP", "ATP", ["1"])


def test_a_bad_smiles_is_named() -> None:
    from foldjet.inputs import check_smiles

    good = {"sequences": [{"ligand": {"id": "B", "smiles": "CCO"}}]}
    check_smiles(good)
    bad = {"sequences": [{"ligand": {"id": "B", "smiles": "C(C"}}]}
    with pytest.raises(InputError, match="Chain B: cannot read the SMILES"):
        check_smiles(bad)


def test_the_input_is_checked_before_the_weights_are_downloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import foldjet.api as api
    from foldjet.models import inference

    calls: list[tuple[bool, bool]] = []
    monkeypatch.setattr(
        inference, "provision", lambda _m, *, weights, ccd: calls.append((weights, ccd))
    )

    def reject(*_: object, **__: object) -> None:
        message = "Chain B: unknown CCD code 'XYZ9'"
        raise InputError(message)

    monkeypatch.setattr(api, "validate_input", reject)
    with pytest.raises(InputError, match="XYZ9"):
        api.predict({"sequences": []}, model="boltz2")
    assert calls == [(False, True)]  # the CCD database only, never the weights


def test_a_missing_weight_file_is_a_library_error() -> None:
    assert issubclass(WeightsNotFoundError, FoldJetError)
    assert issubclass(WeightsNotFoundError, FileNotFoundError)


def test_prediction_result_repr_is_short() -> None:
    from foldjet.result import PredictionResult

    result = object.__new__(PredictionResult)
    for name, value in {
        "name": "q",
        "prediction": SimpleNamespace(coords=torch.zeros(5, 1000, 3)),
        "cifs": ("a", "b"),
        "report": {},
        "output_dir": None,
    }.items():
        object.__setattr__(result, name, value)
    text = repr(result)
    assert text == "PredictionResult(name='q', samples=2, coords_shape=(5, 1000, 3))"


def test_a_model_configuration_in_an_input_directory_is_skipped(
    tmp_path: Path,
) -> None:
    from foldjet.batch import collect_inputs

    (tmp_path / "a.fa").write_text(">A|protein\nMQIF\n")
    (tmp_path / "cfg.yaml").write_text(
        "backend: miniworld\nexecution:\n  compile: false\n"
    )
    (tmp_path / "spec.yaml").write_text("name: s\nfasta:\n  A: a.fa\n")
    with pytest.warns(InputWarning, match="cfg.yaml: a model configuration"):
        found = collect_inputs(tmp_path)
    assert [p.name for p in found] == ["a.fa", "spec.yaml"]


def test_the_batch_target_gets_a_best_cif(tmp_path: Path) -> None:
    from foldjet.batch.layout import StandardLayout

    layout = StandardLayout(SimpleNamespace(samples=None, model="boltz2"))
    for seed, text in (("seed-0", "low"), ("seed-1", "high")):
        (tmp_path / seed).mkdir()
        (tmp_path / seed / "x.cif").write_text(text)
    rows = [
        (0, 0, 0.5, None, None, None, None, None, "seed-0/x.cif"),
        (1, 0, 0.9, None, None, None, None, None, "seed-1/x.cif"),
    ]
    info = {
        "meta": {},
        "seeds": [(0, 0), (1, 1)],
        "rank_basis": "x",
        **dict.fromkeys(
            (
                "timings_s",
                "stages",
                "gpu_s",
                "load_wait_s",
                "graphs",
                "peak_alloc_gib",
                "peak_reserved_gib",
                "worker",
            )
        ),
    }
    layout.finish("t", tmp_path, rows, info)
    assert (tmp_path / "best.cif").read_text() == "high"


def test_the_summary_shows_the_path_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path as PathType

    from foldjet.models.inference import shown_path

    monkeypatch.chdir(tmp_path)
    assert shown_path((tmp_path / "foldjet_out/q").resolve(), None) == PathType(
        "foldjet_out/q"
    )
    assert shown_path((tmp_path / "o").resolve(), "o") == PathType("o")
    assert shown_path(PathType("/elsewhere/q"), None) == PathType("/elsewhere/q")


def test_uff_type_messages_of_metals_are_silenced(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    import foldjet.data.featurise.ref  # noqa: F401

    molecule = Chem.AddHs(Chem.MolFromSmiles("[Zn+2]"))
    AllChem.EmbedMolecule(molecule, randomSeed=0)
    AllChem.UFFOptimizeMolecule(molecule)
    seen = capsys.readouterr()
    assert "UFFTYPER" not in seen.out + seen.err + caplog.text
