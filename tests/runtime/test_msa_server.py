"""--msa-server: result parsing and payload filling, without contacting a server."""

import io
import tarfile

import pytest

from foldjet import msa_server
from foldjet.errors import InputError
from foldjet.query import from_fasta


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
