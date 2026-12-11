"""What `foldjet fold MODEL INPUT` accepts: FASTA, AF3 JSON, YAML, a bare sequence."""

import json

import pytest

from foldjet.errors import InputError
from foldjet.inputs import load_inputs
from foldjet.query import from_fasta, from_sequence, read_query


def test_typed_headers_give_ids_types_ligands_and_msa(tmp_path):
    (tmp_path / "a.a3m").write_text(">query\nMKTAYIAK\n>hit\nMKTAYLAK\n")
    payload = from_fasta(
        ">A|protein|a.a3m\nMKTA\nYIAK\n>B|dna\nACGT\n>C|rna\nACGU\n"
        ">D|ccd\nNAG NAG\n>E|smiles\nCC(=O)Oc1ccccc1C(=O)O\n",
        name="complex",
        base_dir=tmp_path,
    )
    protein, dna, rna, glycan, aspirin = payload["sequences"]
    assert protein["protein"]["id"] == "A"
    assert protein["protein"]["sequence"] == "MKTAYIAK"
    assert protein["protein"]["unpairedMsa"].startswith(">query")
    assert dna == {"dna": {"id": "B", "sequence": "ACGT"}}
    assert rna == {"rna": {"id": "C", "sequence": "ACGU"}}
    assert glycan == {"ligand": {"id": "D", "ccdCodes": ["NAG", "NAG"]}}
    assert aspirin == {"ligand": {"id": "E", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}}


def test_plain_headers_infer_types_and_assign_free_ids():
    payload = from_fasta(
        ">sp|P0CG48|UBC_HUMAN\nmqifvktl\n>B|protein\nMKTA\n>dna strand\nACGTACGT\n",
        name="x",
    )
    ids = [next(iter(c.values()))["id"] for c in payload["sequences"]]
    kinds = [next(iter(c)) for c in payload["sequences"]]
    assert ids == ["A", "B", "C"]
    assert kinds == ["protein", "protein", "dna"]
    assert payload["sequences"][0]["protein"]["sequence"] == "MQIFVKTL"


def test_pdb_style_headers_and_parenthesised_ligands():
    payload = from_fasta(
        "> 3ptb_A | polypeptide(L) | Chain:A\nIVGGYTCG\n"
        "> 3ptb_B | non-polymer | Chain:B\n(CA)\n"
        "> x | polydeoxyribonucleotide\nACGTT\n>plain\n(BEN)\n",
        name="3ptb",
    )
    assert [next(iter(c)) for c in payload["sequences"]] == [
        "protein",
        "ligand",
        "dna",
        "ligand",
    ]
    assert payload["sequences"][1]["ligand"]["ccdCodes"] == ["CA"]
    assert payload["sequences"][3]["ligand"]["ccdCodes"] == ["BEN"]


def test_the_payload_is_a_valid_alphafold3_input():
    payload = from_fasta(">A|protein\nMKTAYIAK\n>B|ccd\nATP\n", name="t")
    inputs = load_inputs(payload)
    assert inputs.name == "t"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("MKTA\n", "must start with"),
        (">A|protein\n>B|protein\nMK\n", "no sequence"),
        (">A|protein\nMK\n>A|protein\nMK\n", "unique"),
        (">A|protein\nMK1\n", "letters only"),
        (">1|protein\nMK\n", "chain ids are letters"),
        (">A|protein|missing.a3m\nMK\n", "MSA file not found"),
        (">A|dna|x.a3m\nACGT\n", "only read for protein and RNA"),
    ],
)
def test_bad_fasta_is_explained(text, match, tmp_path):
    with pytest.raises(InputError, match=match):
        from_fasta(text, name="t", base_dir=tmp_path)


def test_bare_sequence_and_colon_chains():
    assert len(from_sequence("MKTAYIAK")["sequences"]) == 1
    two = from_sequence("MKTA:YIAK")["sequences"]
    assert [c["protein"]["id"] for c in two] == ["A", "B"]


def test_read_query_detects_each_form(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "my target.fasta").write_text(">A|protein\nMKTA\n")
    query = read_query("my target.fasta")
    assert (query.kind, query.name) == ("fasta", "my_target")
    (tmp_path / "noext").write_text(">x\nMKTA\n")
    assert read_query("noext").kind == "fasta"
    (tmp_path / "in.json").write_text(json.dumps({"name": "fromjson", "sequences": []}))
    query = read_query("in.json")
    assert (query.kind, query.name, query.source) == (
        "json",
        "fromjson",
        tmp_path / "in.json",
    )
    query = read_query("MKTAYIAK:MKTA")
    assert (query.kind, query.name) == ("sequence", "query")


def test_read_query_explains_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(InputError, match="Input not found"):
        read_query("does/not/exist.fasta")
    with pytest.raises(InputError, match="fold-batch"):
        read_query(str(tmp_path))
