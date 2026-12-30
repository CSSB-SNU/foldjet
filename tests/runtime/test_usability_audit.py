"""Findings of the clean-environment audit: order of checks, messages, help text."""

from __future__ import annotations

import re
import socket
import urllib.error
from pathlib import Path  # used at run time by the summary test
from types import SimpleNamespace
from typing import Any

import click
import pytest
from click.testing import CliRunner

from foldjet.cli import app
from foldjet.errors import InputError, InputWarning
from foldjet.models import inference
from foldjet.models.checkpoints import download
from foldjet.models.checkpoints.commands import model_lists
from foldjet.models.io.options import FoldArguments
from foldjet.runtime.inputs import check_residues, check_smiles
from foldjet.runtime.query import read_query

URL = "https://huggingface.co/x"
SEQUENCE = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)


def _arguments(source: str, **options: Any) -> FoldArguments:
    return FoldArguments(model="boltz2", query=source, **options)


@pytest.fixture
def no_download(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool, bool]]:
    """Record provision calls; the GPU check passes."""
    calls: list[tuple[str, bool, bool]] = []
    monkeypatch.setattr(
        inference,
        "provision",
        lambda model, *, weights, ccd: calls.append((model, weights, ccd)),
    )
    monkeypatch.setattr(inference, "check_gpu", lambda device: device)
    return calls


# 3: input validation before any download


def test_a_bad_smiles_stops_before_anything_is_downloaded(
    tmp_path: Path, no_download: list, capfd: pytest.CaptureFixture[str]
) -> None:
    fasta = tmp_path / "x.fasta"
    fasta.write_text(f">A|protein\n{SEQUENCE}\n>B|smiles\nC1CC(CC\n")
    with pytest.raises(InputError) as error:
        inference.execute(_arguments(str(fasta), out=tmp_path / "out"))
    assert no_download == []
    assert str(error.value).startswith("Chain B: invalid SMILES 'C1CC(CC'")
    assert "\n" not in str(error.value)
    assert "SMILES Parse Error" not in capfd.readouterr().err  # RDKit stays quiet


def test_a_bad_ccd_code_stops_before_the_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_download: list
) -> None:
    from foldjet.data import ccd

    database = tmp_path / "ccd"
    database.mkdir()
    monkeypatch.setattr(ccd, "default_path", lambda: database)
    monkeypatch.setattr(
        ccd, "CCDDatabase", lambda _path: SimpleNamespace(lookup={"ATP"})
    )
    fasta = tmp_path / "x.fasta"
    fasta.write_text(f">A|protein\n{SEQUENCE}\n>B|ccd\nXYZ9\n")
    with pytest.raises(InputError, match="Chain B: unknown CCD code 'XYZ9'"):
        inference.execute(_arguments(str(fasta), out=tmp_path / "out"))
    # only the small CCD database was provisioned, never the weights
    assert no_download == [("boltz2", False, True)]


def test_a_bad_configuration_file_stops_before_any_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_download: list
) -> None:
    """A file that exists but is wrong: caught by resolve_cli_config, downloads idle."""
    config = tmp_path / "cfg.yaml"
    config.write_text("trunk:\n  recycle: 3\n")  # recycles, misspelt
    with pytest.raises((click.ClickException, click.UsageError, ValueError)):
        inference.execute(_arguments(SEQUENCE, out=tmp_path / "out", config=config))
    assert no_download == []


def test_a_good_input_provisions_the_database_before_the_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_download: list
) -> None:
    class StopError(Exception):
        pass

    def stop(*_a: object, **_k: object) -> None:
        raise StopError

    monkeypatch.setattr(inference, "predict", stop)  # after both provisions
    with pytest.raises(StopError):
        inference.execute(_arguments(SEQUENCE, out=tmp_path / "out"))
    assert no_download == [("boltz2", False, True), ("boltz2", True, False)]


# 4, 5: messages


def test_smiles_message_names_the_chain_and_string() -> None:
    check_smiles("A", "NC(=N)c1ccccc1")
    with pytest.raises(InputError, match=r"Chain B: invalid SMILES 'C1CC\(CC'"):
        check_smiles("B", "C1CC(CC")


@pytest.mark.parametrize("letter", ["J", "O", "U", "B", "Z"])
def test_protein_letters_that_are_no_amino_acid_are_refused(letter: str) -> None:
    with pytest.raises(InputError) as error:
        inference.validate_chemistry(read_query(f"MKT{letter}AYIAK"))
    text = str(error.value)
    assert "Chain A" in text
    assert f"{letter!r}" in text
    assert "position 4" in text


def test_x_and_lower_case_protein_letters_are_accepted() -> None:
    inference.validate_chemistry(read_query("MKTXAYIAK"))
    inference.validate_chemistry(read_query("mktaayiak"))


def test_nucleic_acid_letters_follow_their_type(tmp_path: Path) -> None:
    check_residues("A", "dna", "ACGTN")
    check_residues("A", "rna", "ACGUN")
    with pytest.raises(InputError, match="dna residue 'U'"):
        check_residues("A", "dna", "ACGU")
    with pytest.raises(InputError, match="rna residue 'T'"):
        check_residues("A", "rna", "ACGT")
    fasta = tmp_path / "n.fasta"
    fasta.write_text(">A|dna\nACGUACGU\n")
    with pytest.raises(InputError, match="Chain A: invalid dna residue 'U'"):
        inference.validate_chemistry(read_query(str(fasta)))


# 6: bare nucleotide sequences


def test_a_bare_acgt_sequence_says_it_is_taken_as_dna() -> None:
    with pytest.warns(
        InputWarning, match=r"Treating this as DNA \(letters ACGT only\)"
    ):
        query = read_query("ACGTACGTAC")
    assert "dna" in query.source["sequences"][0]


def test_a_bare_acgu_sequence_says_it_is_taken_as_rna() -> None:
    with pytest.warns(InputWarning, match=r"as RNA \(letters ACGU only\)"):
        read_query("ACGUACGUAC")


def test_a_bare_protein_sequence_is_silent(recwarn: pytest.WarningsRecorder) -> None:
    read_query(SEQUENCE)
    assert not [w for w in recwarn if issubclass(w.category, InputWarning)]


# 7: network errors


class FakeConnectionError(Exception):  # stands for requests' ConnectionError
    pass


FakeConnectionError.__name__ = "ConnectionError"


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError("Name or service not known"),
        socket.gaierror("no route"),
        TimeoutError(),
        ConnectionResetError(),
        FakeConnectionError("HTTPSConnectionPool: Max retries exceeded"),
    ],
)
def test_connection_failures_become_one_message(error: Exception) -> None:
    artifact = download.Artifact(
        name="w.bin", sha256="0" * 64, size=1, url="https://huggingface.co/x/w.bin"
    )
    with (
        pytest.raises(download.NetworkUnavailableError) as raised,
        download._reachable(artifact),
    ):
        raise error
    text = str(raised.value)
    assert text.startswith("cannot reach huggingface.co: check your network/proxy")
    assert "WEIGHTS.md#offline" in text
    assert "\n" not in text


def test_a_wrapped_cause_is_found_and_a_http_answer_is_not_a_network_error() -> None:
    outer = RuntimeError("outer")
    outer.__cause__ = socket.gaierror("x")
    assert download.is_network_error(outer)
    http = urllib.error.HTTPError("https://h/x", 404, "Not Found", {}, None)  # type: ignore[arg-type]
    assert not download.is_network_error(http)
    assert not download.is_network_error(ValueError("bad"))


def test_a_failed_install_over_the_network_is_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_a: object, **_k: object) -> None:
        raise download.network_error(URL)

    monkeypatch.setattr(download, "_install", fail)
    monkeypatch.setattr(download, "_to_download", lambda *_a: [])
    (result,) = download.download_weights(["boltz2"], root=tmp_path)
    assert result.network
    assert not result.installed


# 8: --no-download


def test_no_download_gives_one_message_for_an_automatic_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from foldjet.models.checkpoints import miniworld

    def missing(_model: str) -> Path:
        raise FileNotFoundError

    monkeypatch.setattr(miniworld, "resolve_native", missing)
    with pytest.raises(click.ClickException) as error:
        inference.require_weights("esmfold2")
    assert error.value.message == (
        "weights for esmfold2 are not installed and --no-download is set; "
        "run: foldjet weights download esmfold2"
    )
    with pytest.raises(click.ClickException, match="foldjet weights register af3"):
        inference.require_weights("af3")


# 10: --out reuse


def test_a_used_out_directory_is_warned_about(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inference._warn_reused(tmp_path / "missing")
    inference._warn_reused(None)
    (tmp_path / "empty").mkdir()
    inference._warn_reused(tmp_path / "empty")
    assert capsys.readouterr().err == ""
    used = tmp_path / "used"
    used.mkdir()
    (used / "best.cif").write_text("x")
    inference._warn_reused(used)
    err = capsys.readouterr().err
    assert f"output directory {used} is not empty" in err
    assert "older samples stay" in err


# 11, 12: weights help and list


def test_weights_help_names_every_catalog_model() -> None:
    automatic, manual = model_lists()
    assert "opendde-v2" in automatic
    assert {"mol1", "openfold3-preview2"} <= set(manual)
    result = CliRunner().invoke(app, ["weights", "--help"], env={"COLUMNS": "400"})
    text = re.sub(r"\s+", " ", result.output)
    from foldjet.models.checkpoints.download import catalog

    for model in catalog()["models"]:
        assert model in text, model


def test_weights_list_shows_the_download_size_with_shared_models() -> None:
    sizes = {}
    for model in ("esmfold2", "chai1"):
        total = download.download_size([model], official=True)
        assert total >= download.model_pin(model).size
        sizes[model] = total
    assert sizes["esmfold2"] > 25e9  # the shared ESM-C 6B language model
    both = download.download_size(["esmfold2", "chai1"])
    assert both <= sizes["esmfold2"] + sizes["chai1"]
    result = CliRunner().invoke(app, ["weights", "list"], env={"COLUMNS": "400"})
    assert result.exit_code == 0, result.output
    assert "Download GB" in result.output
    row = next(line for line in result.output.splitlines() if "esmfold2 " in line)
    assert f"{sizes['esmfold2'] / 1e9:.2f}" in row


def test_the_dry_run_total_uses_the_same_numbers() -> None:
    result = CliRunner().invoke(
        app, ["weights", "download", "esmfold2", "chai1", "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    size = download.download_size(["esmfold2", "chai1"]) / 1e9
    assert f"Pinned source files: {size:.2f} GB" in result.output


# 13, 14: cosmetics


def test_fold_help_calls_the_argument_input_everywhere() -> None:
    result = CliRunner().invoke(app, ["fold", "--help"], env={"COLUMNS": "100"})
    assert "INPUT" in result.output
    assert "QUERY" not in result.output
    assert "--name" in result.output
    assert "MSA.a3m" not in result.output


def test_models_table_hides_a_constant_status_column() -> None:
    result = CliRunner().invoke(app, ["models"], env={"COLUMNS": "200"})
    assert result.exit_code == 0
    assert "implemented" not in result.output


def test_name_sets_the_output_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_download: list
) -> None:
    seen: list[Any] = []

    def predict(inputs: Any, config: Any, **options: Any) -> SimpleNamespace:
        seen.append((inputs, options))
        return SimpleNamespace(report={})

    monkeypatch.setattr(inference, "predict", predict)
    monkeypatch.chdir(tmp_path)
    inference.execute(_arguments(SEQUENCE, name="ubiquitin"))
    payload, options = seen[0]
    assert payload["name"] == "ubiquitin"
    assert options["out"] == tmp_path / "ubiquitin"  # FOLDJET_RUNS is tmp_path


# 15: progress


def test_progress_lines_carry_bytes_and_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    lines: list[str] = []
    reported = threading.Event()

    def report(line: str) -> None:
        lines.append(line)
        reported.set()

    monkeypatch.setattr(download.sys.stderr, "isatty", lambda: False)
    monkeypatch.setattr(download, "_HEARTBEAT_SECONDS", 0.01)
    artifact = download.Artifact(
        name="w.bin", sha256="0" * 64, size=10**9, url="https://x"
    )
    with download._heartbeat(artifact, lambda: 5 * 10**8, report):
        assert reported.wait(5)
    assert "0.50 of 1.00 GB (50%)" in lines[0]
    assert "MB/s" in lines[0]


def test_the_steady_interval_is_ten_seconds() -> None:
    assert download._HEARTBEAT_SECONDS == 10.0


# 17: option files


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ("--checkpoint", "--checkpoint: file not found: /nonexistent.pt"),
        ("--config", "--config: file not found: /nonexistent.pt"),
    ],
)
def test_a_missing_option_file_names_the_option(option: str, message: str) -> None:
    result = CliRunner().invoke(
        app, ["fold", "boltz2", SEQUENCE, option, "/nonexistent.pt"]
    )
    assert result.exit_code != 0
    assert message in result.output
    assert "Errno" not in result.output


# 14: the summary shows what the README shows


def test_the_summary_prints_paths_relative_to_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "foldjet_out" / "query"
    report = {"prediction_cifs": [str(out / "query-seed0-0.cif")]}
    text = inference.summary(report, out)
    assert "Wrote 1 structure(s) to foldjet_out/query\n" in text + "\n"
    assert (
        "report (confidences, settings): foldjet_out/query/query-seed0-0.json" in text
    )
    elsewhere = inference.summary(report, Path("/elsewhere/query"))
    assert "to /elsewhere/query" in elsewhere
