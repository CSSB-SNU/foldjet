"""--msa-server: result parsing and payload filling, without contacting a server."""

import io
import tarfile

import pytest

from foldjet.errors import InputError
from foldjet.runtime import msa_server
from foldjet.runtime.query import from_fasta


def _archive(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_blocks_split_queries_and_join_databases():
    archive = _archive(
        {
            "uniref.a3m": ">101\nMKTA\n>hitA\nMKSA\n\x00>102\nGGGG\n>hitB\nGGAG\n",
            "bfd.mgnify30.metaeuk30.smag30.a3m": ">101\nMKTA\n>envA\nMRTA\n\x00",
        }
    )
    blocks = msa_server._blocks(
        archive, ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m", "absent.a3m")
    )
    assert blocks[101] == ">101\nMKTA\n>hitA\nMKSA\n>101\nMKTA\n>envA\nMRTA\n"
    assert blocks[102] == ">102\nGGGG\n>hitB\nGGAG\n"


def test_add_msas_fills_missing_chains_pairs_heteromers_and_reuses(
    tmp_path, monkeypatch
):
    calls = []

    def search(sequences, *, paired, log) -> tuple:
        calls.append((list(sequences), paired))
        return (
            [f">101\n{s}\n" for s in sequences],
            [f">pair\n{s}\n" for s in sequences] if paired else None,
        )

    monkeypatch.setattr(msa_server, "search", search)
    payload = from_fasta(
        ">A|protein\nMKTA\n>B|protein\nMKTA\n>C|protein\nGGGG\n>D|ccd\nATP\n", name="t"
    )
    filled = msa_server.add_msas(payload, cache=tmp_path / "msa", log=lambda _: None)
    assert calls == [(["MKTA", "GGGG"], True)]
    chains = [c["protein"] for c in filled["sequences"][:3]]
    assert chains[0]["unpairedMsa"] == ">101\nMKTA\n"
    assert chains[2]["pairedMsa"] == ">pair\nGGGG\n"
    assert payload["sequences"][0]["protein"]["unpairedMsa"] == ""  # not mutated
    again = msa_server.add_msas(payload, cache=tmp_path / "msa", log=lambda _: None)
    assert len(calls) == 1
    assert again == filled


def test_add_msas_leaves_given_alignments_and_monomers_unpaired(tmp_path, monkeypatch):
    calls = []

    def search(sequences, *, paired, log) -> tuple:
        calls.append(paired)
        return [">101\nX\n" for _ in sequences], None

    monkeypatch.setattr(msa_server, "search", search)
    done = from_fasta(">A|protein\nMKTA\n", name="t")
    done["sequences"][0]["protein"]["unpairedMsa"] = ">q\nMKTA\n"
    assert msa_server.add_msas(done, cache=tmp_path, log=print) == done
    assert calls == []
    single = from_fasta(">A|protein\nMKTA\n>B|protein\nMKTA\n", name="t")
    msa_server.add_msas(single, cache=tmp_path / "m", log=lambda _: None)
    assert calls == [False]


def test_yaml_inputs_are_refused(tmp_path):
    with pytest.raises(InputError, match="not YAML"):
        msa_server.add_msas(tmp_path / "in.yaml", cache=tmp_path)


def test_a_rate_limit_stops_without_retrying(monkeypatch):
    import urllib.error

    calls = []

    def urlopen(request, timeout) -> object:
        calls.append(request.full_url)
        raise urllib.error.HTTPError(
            request.full_url, 429, "Too Many Requests", {}, None
        )

    monkeypatch.setattr(msa_server.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(msa_server.time, "sleep", lambda _: pytest.fail("retried"))
    with pytest.raises(
        msa_server.MSAServerError, match=r"HTTP 429.*not retry.*file\.a3m"
    ):
        msa_server.search(["MKTA"], paired=False, log=lambda _: None)
    assert len(calls) == 1


def test_ratelimit_status_stops_without_retrying(monkeypatch):
    monkeypatch.setattr(
        msa_server, "_request", lambda *a, **k: b'{"status": "RATELIMIT"}'
    )
    with pytest.raises(msa_server.MSAServerError, match="rate-limiting"):
        msa_server.search(["MKTA"], paired=False, log=lambda _: None)


def test_a_slow_search_reports_elapsed_time_and_times_out(monkeypatch):
    clock = iter(range(0, 10_000, 20))
    monkeypatch.setattr(msa_server.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(msa_server.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        msa_server, "_request", lambda *a, **k: b'{"status": "RUNNING"}'
    )
    from foldjet.config import scoped_config

    lines = []
    with (
        scoped_config({"runtime.msa_timeout": 100}),
        pytest.raises(
            msa_server.MSAServerError, match=r"within 100 s.*>A\|protein\|file\.a3m"
        ),
    ):
        msa_server._wait("t", lines.append)
    assert any("s elapsed" in line for line in lines)


def test_a_server_outage_is_a_one_line_error(monkeypatch):
    import urllib.error

    def urlopen(request, timeout) -> object:
        message = "down"
        raise urllib.error.URLError(message)

    monkeypatch.setattr(msa_server.urllib.request, "urlopen", urlopen)
    with pytest.raises(msa_server.MSAServerError, match="unreachable"):
        msa_server._request("https://x/y")


def test_batch_inputs_get_their_msas_in_json_copies(tmp_path, monkeypatch):
    import json

    from foldjet.runtime.batch import add_msa_server_msas

    searched = []

    def search(sequences, *, paired, log) -> tuple:
        searched.append(list(sequences))
        return [f">101\n{s}\n" for s in sequences], None

    monkeypatch.setattr(msa_server, "search", search)
    (tmp_path / "a.fasta").write_text(">A|protein\nMKTA\n")
    (tmp_path / "b.fasta").write_text(">A|protein\nGGGG\n")
    (tmp_path / "done.fasta").write_text(">A|protein\nCCCC\n")
    out = tmp_path / "out"
    (out / "done").mkdir(parents=True)
    (out / "done" / "done").write_text("")
    files = [tmp_path / n for n in ("a.fasta", "b.fasta", "done.fasta")]
    prepared = add_msa_server_msas(files, out, log=lambda _: None)
    assert [p.name for p in prepared] == ["a.json", "b.json", "done.fasta"]
    assert searched == [["MKTA"], ["GGGG"]]
    data = json.loads(prepared[0].read_text())
    assert data["name"] == "a"
    assert data["sequences"][0]["protein"]["unpairedMsa"] == ">101\nMKTA\n"


def test_batch_msa_server_refuses_yaml(tmp_path):
    from foldjet.runtime.batch import add_msa_server_msas

    (tmp_path / "x.yaml").write_text(
        "name: x\nchain_letters: {0: A}\nfasta: {A: a.fasta}\n"
    )
    with pytest.raises(InputError, match=r"x\.yaml: --msa-server works with FASTA"):
        add_msa_server_msas([tmp_path / "x.yaml"], tmp_path / "o", log=print)
