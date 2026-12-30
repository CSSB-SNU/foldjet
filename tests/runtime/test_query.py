"""What `foldjet fold MODEL INPUT` accepts: FASTA, AF3 JSON, YAML, a bare sequence."""

import json

import pytest

from foldjet.errors import InputError, InputWarning
from foldjet.runtime.inputs import load_inputs
from foldjet.runtime.query import from_fasta, from_sequence, read_query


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


def _entries(payload: dict) -> list:
    return [(k, v) for c in payload["sequences"] for k, v in c.items()]


def test_rcsb_headers_give_one_copy_per_listed_chain():
    payload = from_fasta(
        ">1HSG_1|Chains A, B|HIV-1 PROTEASE|Human immunodeficiency virus 1 (11676)\n"
        "PQITLWQRPLVTIKIGG\n",
        name="1hsg",
    )
    ((kind, body),) = _entries(payload)
    assert (kind, body["id"]) == ("protein", ["A", "B"])
    assert body["sequence"] == "PQITLWQRPLVTIKIGG"
    assert len(load_inputs(payload).payload["sequences"]) == 1


def test_rcsb_headers_with_three_chains_auth_ids_and_a_single_chain():
    three = from_fasta(">X_1|Chains A, B, C|P\nMKTA\n", name="x")
    assert _entries(three)[0][1]["id"] == ["A", "B", "C"]
    auth = from_fasta(
        ">X_1|Chains A[auth H], B[auth L]|FAB\nMKTA\n>X_2|Chain C|Z\nGGGG\n", name="x"
    )
    assert [b["id"] for _, b in _entries(auth)] == [["H", "L"], "C"]
    single = from_fasta(">1UBQ_1|Chain A|UBIQUITIN\nMQIF\n", name="x")
    assert _entries(single)[0][1]["id"] == "A"


def test_rcsb_chain_names_never_collide_with_explicit_or_free_ids():
    payload = from_fasta(
        ">A|protein\nMKTA\n>X_1|Chains B, C|P\nGGGG\n>plain\nTTTT\n", name="x"
    )
    ids = [b["id"] for _, b in _entries(payload)]
    assert ids == ["A", ["B", "C"], "D"]


def test_rcsb_chain_names_that_are_no_chain_ids_are_numbered_not_dropped():
    payload = from_fasta(">X_1|Chains a, b|P\nMKTA\n", name="x")
    assert _entries(payload)[0][1]["id"] == [
        "A",
        "B",
    ]  # numbered: lowercase ids are not used
    again = from_fasta(">X_1|Chains 1, 2, 3|P\nMKTA\n", name="x")
    assert _entries(again)[0][1]["id"] == ["A", "B", "C"]


def test_rcsb_header_with_an_unreadable_list_warns_loudly():
    with pytest.warns(InputWarning, match="ONE copy"):
        payload = from_fasta(">X_1|Chains A; B??|P\nMKTA\n", name="x")
    assert _entries(payload)[0][1]["id"] == "A"


def test_explicit_typed_records_are_unchanged():
    payload = from_fasta(">A|protein\nMKTA\n>B|protein\nMKTA\n", name="x")
    assert [b["id"] for _, b in _entries(payload)] == ["A", "B"]


def test_modified_residues_inline_become_af3_modifications():
    payload = from_fasta(
        ">A|protein\nMQIFKE(SEP)TLH\n>B|dna\nAT(5CM)GC\n>C|rna\nA(PSU)GC\n"
        ">D|protein\nMK(XYZ)TA\n",
        name="x",
    )
    protein, dna, rna, unknown = (b for _, b in _entries(payload))
    assert protein["sequence"] == "MQIFKESTLH"
    assert protein["modifications"] == [{"ptmType": "SEP", "ptmPosition": 7}]
    assert dna["sequence"] == "ATNGC"
    assert dna["modifications"] == [{"modificationType": "5CM", "basePosition": 3}]
    assert rna["modifications"] == [{"modificationType": "PSU", "basePosition": 2}]
    assert unknown["sequence"] == "MKXTA"  # no known parent: X, the CCD code decides
    assert unknown["modifications"] == [{"ptmType": "XYZ", "ptmPosition": 3}]
    load_inputs(payload)  # accepted by the AF3 input parser


def test_a_canonical_code_in_parentheses_is_just_the_letter():
    payload = from_fasta(">B|dna\n(DC)(DG)(DT)A\n", name="x")
    body = _entries(payload)[0][1]
    assert body["sequence"] == "CGTA"
    assert "modifications" not in body


def test_unreadable_modification_says_how_to_write_one():
    with pytest.raises(InputError, match=r"inline as its CCD code"):
        from_fasta(">A|protein\nMK(SE\n", name="x")
    with pytest.raises(InputError, match=r"inline as its CCD code"):
        from_fasta(">A|protein\nMK*TA\n", name="x")


def test_a_mistyped_type_lists_the_valid_ones():
    with pytest.raises(
        InputError,
        match=r"unknown molecule type 'prot'.*protein, dna, rna, ccd, smiles",
    ):
        from_fasta(">A|prot\nMKTA\n", name="x")
    with pytest.raises(InputError, match="did you mean 'smiles'"):
        from_fasta(">B|smile\nCCO\n", name="x")
    with pytest.raises(InputError, match="ligand"):
        from_fasta(">B|ligand\nCCO\n", name="x")


def test_database_headers_are_still_labels():
    payload = from_fasta(">sp|P0CG48|UBC_HUMAN\nMQIF\n>tr|Q1|Z\nGGGG\n", name="x")
    assert [b["id"] for _, b in _entries(payload)] == ["A", "B"]


def test_x_in_a_protein_warns():
    with pytest.warns(InputWarning, match="contains X"):
        from_fasta(">A|protein\nMKXTA\n", name="x")


def test_unknown_ccd_codes_are_named_with_their_chain():
    from foldjet.runtime.inputs import check_ccd_codes

    payload = from_fasta(
        ">A|protein\nMKTA\n>B|ccd\nXYZ9\n>C|protein\nMK(SEP)\n", name="x"
    )
    with pytest.raises(InputError, match=r"Chain B: unknown CCD code 'XYZ9'"):
        check_ccd_codes({"SEP"}, payload)
    check_ccd_codes({"XYZ9", "SEP"}, payload)
