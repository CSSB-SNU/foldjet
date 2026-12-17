"""What a new user hits first: downloads that resume, typos, FASTA everywhere, --out."""

from __future__ import annotations

import io
import json
import threading
from typing import TYPE_CHECKING, Any, Self

import pytest
from click.testing import CliRunner

from foldjet.cli import app
from foldjet.models.checkpoints import download
from foldjet.models.checkpoints.download import Artifact
from foldjet.models.io.paths import run_directory

if TYPE_CHECKING:
    from pathlib import Path

DATA = bytes(range(256)) * 64  # 16 KiB


class _Response(io.BytesIO):
    def __init__(self, body: bytes, status: int) -> None:
        super().__init__(body)
        self.status = status

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _server(seen: list[dict[str, str]], *, honour_range: bool) -> Any:
    def urlopen(request: Any, timeout: float) -> _Response:
        headers = dict(request.header_items())
        seen.append(headers)
        start = headers.get("Range", "bytes=0-")[6:-1]
        if honour_range and start != "0":
            return _Response(DATA[int(start) :], 206)
        return _Response(DATA, 200)

    return urlopen


def _artifact() -> Artifact:
    return Artifact(name="w.bin", sha256="0" * 64, size=len(DATA), url="https://x/w")


@pytest.mark.parametrize("honour_range", [True, False])
def test_download_resumes_a_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, honour_range: bool
) -> None:
    seen: list[dict[str, str]] = []
    monkeypatch.setattr(
        download.urllib.request, "urlopen", _server(seen, honour_range=honour_range)
    )
    partial = tmp_path / "w.bin.partial"
    partial.write_bytes(DATA[:5000])  # an earlier, interrupted run
    download._download(_artifact(), partial)
    assert seen[0]["Range"] == "bytes=5000-"
    assert partial.read_bytes() == DATA  # appended on 206, rewritten on 200


def test_download_skips_a_complete_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, str]] = []
    monkeypatch.setattr(
        download.urllib.request, "urlopen", _server(seen, honour_range=True)
    )
    partial = tmp_path / "w.bin.partial"
    partial.write_bytes(DATA)
    download._download(_artifact(), partial)
    assert seen == []


def test_model_typo_suggests_the_closest_name() -> None:
    result = CliRunner().invoke(app, ["fold", "bolt2", "MKTAYIAK"])
    assert result.exit_code != 0
    assert "Did you mean 'boltz2'" in result.output


def test_load_inputs_reads_fasta(tmp_path: Path) -> None:
    import foldjet

    fasta = tmp_path / "pair.fasta"
    fasta.write_text(">A|protein\nMKTAYIAK\n>B|smiles\nCCO\n")
    inputs = foldjet.load_inputs(fasta)
    payload = json.loads(json.dumps(inputs.payload))
    assert payload["name"] == "pair"
    kinds = [next(iter(s)) for s in payload["sequences"]]
    assert kinds == ["protein", "ligand"]


def test_out_must_not_be_a_file(tmp_path: Path) -> None:
    afile = tmp_path / "afile"
    afile.write_text("")
    with pytest.raises(ValueError, match="is a file"):
        run_directory(afile)


# --- no-MSA warning, downloads from the Python API ------------------------------------


@pytest.mark.parametrize(
    ("model", "protein", "warns"),
    [
        ("boltz2", {"sequence": "MQIF", "unpairedMsa": ""}, True),
        ("boltz2", {"sequence": "MQIF"}, True),
        ("boltz2", {"sequence": "MQIF", "unpairedMsa": ">q\nMQIF\n"}, False),
        ("boltz2", {"sequence": "MQIF", "unpairedMsaPath": "a.a3m"}, False),
        ("esmfold2", {"sequence": "MQIF", "unpairedMsa": ""}, False),
    ],
)
def test_folding_without_an_msa_is_announced(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    model: str,
    protein: dict[str, str],
    *,
    warns: bool,
) -> None:
    from foldjet.models.inference import warn_without_msa

    data = {"name": "x", "sequences": [{"protein": {"id": "A", **protein}}]}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(data))
    for source in (data, path):
        warn_without_msa(model, source)
        assert ("--msa-server" in capsys.readouterr().err) is warns


def test_no_msa_warning_for_nucleic_acids(capsys: pytest.CaptureFixture[str]) -> None:
    from foldjet.models.inference import warn_without_msa

    warn_without_msa("boltz2", {"sequences": [{"dna": {"id": "A", "sequence": "AC"}}]})
    assert not capsys.readouterr().err


@pytest.mark.parametrize("download", [True, False])
def test_load_model_downloads_on_first_use(
    monkeypatch: pytest.MonkeyPatch, *, download: bool
) -> None:
    import foldjet
    from foldjet import api
    from foldjet.models import inference

    calls: list[tuple[str, bool, bool]] = []
    monkeypatch.setattr(
        inference,
        "provision",
        lambda model, *, weights, ccd: calls.append((model, weights, ccd)),
    )

    class StopError(Exception):
        pass

    def stop(*_: object) -> None:
        raise StopError

    monkeypatch.setattr(api, "_model_options", stop)
    with pytest.raises(StopError):
        foldjet.load_model("boltz2", download=download)
    assert calls == ([("boltz2", True, True)] if download else [])


def test_a_download_without_a_terminal_reports_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines: list[str] = []
    reported = threading.Event()

    def report(line: str) -> None:
        lines.append(line)
        reported.set()

    monkeypatch.setattr(download.sys.stderr, "isatty", lambda: False)
    monkeypatch.setattr(download, "_HEARTBEAT_SECONDS", 0.01)
    with download._heartbeat(_artifact(), lambda: len(DATA) // 2, report):
        assert reported.wait(5)
    assert "w.bin" in lines[0]
    assert "(50%)" in lines[0]


def test_first_use_download_size_counts_the_language_model(tmp_path: Path) -> None:
    cache = tmp_path / ".weights"
    files = download._to_download("esmfold2", tmp_path, cache)
    assert sum(item.size for item in files) > 25e9
    native = download.native_path("esmfold2", tmp_path)
    native.parent.mkdir(parents=True)
    native.touch()
    converted = download._to_download("esmfold2", tmp_path, cache)
    assert 0 < len(converted) < len(files)
