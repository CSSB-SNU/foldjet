"""ESM3 (esm3-sm-open-v1) design model: tokens, schedule, licence gate, a tiny trunk. CPU only, no weights."""

import io

import numpy as np
import pytest
import torch

from foldjet.models.design.models.esm3 import constants as C
from foldjet.models.design.models.esm3 import frames
from foldjet.models.design.models.esm3 import tokens as T
from foldjet.models.design.models.esm3.generate import (
    GenerationConfig,
    num_to_sample,
    temperatures,
    top_p_filter,
)
from foldjet.models.design.shared import terms


def test_sequence_tokens_roundtrip_and_mask():
    ids = T.encode_sequence("MK_A|")
    assert ids[0] == C.SEQUENCE_BOS and ids[-1] == C.SEQUENCE_EOS
    assert ids[3] == C.SEQUENCE_MASK and ids[5] == C.SEQUENCE_CHAINBREAK
    assert T.decode_sequence(ids) == "MK_A|"
    with pytest.raises(ValueError, match="not an ESM3 token"):
        T.encode_sequence("MK1")


def test_ss8_and_sasa_tokens():
    assert T.decode_ss8(T.encode_ss8("GH_E")) == "GH_E"
    ids = T.encode_sasa([0.1, 1.0, None, 200.0])
    assert ids.tolist() == [0, 3, 4, 0, 18, 0]
    with pytest.raises(ValueError, match="NaN"):
        T.encode_sasa([float("nan")])


@pytest.mark.parametrize("total", [1, 5, 8, 20, 223])
def test_schedule_unmasks_everything_exactly(total):
    plan = num_to_sample(GenerationConfig(steps=20), total)
    assert sum(plan) == total and all(k >= 0 for k in plan)
    assert len(plan) == min(20, total)


def test_temperature_annealing_ends_near_greedy():
    temps = temperatures(GenerationConfig(steps=5), 5)
    assert temps[0] == 1.0 and temps[-1] == pytest.approx(1e-6)


def test_top_p_keeps_at_least_one():
    logits = torch.tensor([[5.0, 1.0, 0.0]])
    kept = top_p_filter(logits, 0.01)
    assert (kept > -1e30).sum() == 1


def test_frames_are_rigid_and_missing_residues_have_none():
    coords = torch.randn(1, 4, 3, 3) * 3
    coords[0, 2] = float("nan")
    rot, trans, valid = frames.frames_from_backbone(coords)
    assert valid.tolist() == [[True, True, False, True]]
    eye = torch.eye(3)
    assert torch.allclose(rot[0, 0] @ rot[0, 0].T, eye, atol=1e-5)
    assert torch.allclose(rot[0, 2], eye)
    back = frames.backbone_from_frames(rot, trans)
    assert back.shape == (1, 4, 3, 3)


def test_licence_is_shown_and_never_auto_accepted(tmp_path):
    (tmp_path / "README.md").write_text("model card text")
    out = io.StringIO()
    with pytest.raises(terms.TermsNotAccepted, match="--accept-terms"):
        terms.require("esm3", accepted=False, weights=tmp_path, stream=out)
    text = out.getvalue()
    assert (
        "Cambrian Non-Commercial" in text
        and "MIT" in text
        and "model card text" in text
    )
    terms.require("esm3", accepted=True, weights=tmp_path, stream=io.StringIO())


def test_tiny_trunk_forward_and_padding_invariance():
    from foldjet.models.design.models.esm3.model import ESM3, build_prompt

    torch.manual_seed(0)
    model = ESM3(d_model=64, n_heads=4, v_heads=4, n_layers=2).eval()
    model.transformer.blocks[0].geom_attn.head_chunk = 2
    length = 10
    seq = torch.randint(4, 24, (1, length))
    seq[0, 0], seq[0, -1] = C.SEQUENCE_BOS, C.SEQUENCE_EOS
    struct = torch.full_like(seq, C.STRUCTURE_MASK)
    zeros = torch.zeros_like(seq)
    coords = torch.randn(1, length, 3, 3) * 4
    coords[0, 0] = coords[0, -1] = float("inf")
    with torch.no_grad():
        plain = model.logits(
            build_prompt(seq, struct, zeros, zeros, coords), "sequence"
        )
        pad = 6
        real = torch.arange(length + pad)[None] < length
        pseq = torch.nn.functional.pad(seq, (0, pad), value=C.SEQUENCE_PAD)
        pst = torch.nn.functional.pad(struct, (0, pad), value=C.STRUCTURE_PAD)
        pz = torch.zeros_like(pseq)
        pco = torch.nn.functional.pad(coords, (0, 0, 0, 0, 0, pad), value=float("inf"))
        padded = model.logits(
            build_prompt(pseq, pst, pz, pz, pco, real=real), "sequence"
        )
    assert plain.shape == (1, length, 64)
    assert torch.allclose(plain, padded[:, :length], atol=1e-4)


# ---------------------------------------------------------------------------------------------- annotations and complexes
def _tables(root):
    """A miniature of the release's ``data`` folder: 12 keywords, 2 InterPro entries, 3 residue annotations."""
    data = root / "data"
    data.mkdir(parents=True)
    keywords = [
        "kinase",
        "binding",
        "atp",
        "atp binding",
        "zinc",
        "zinc ion",
        "dna",
        "transcription",
        "membrane",
        "transport",
        "heme",
        "iron",
    ]
    (data / "keyword_vocabulary_safety_filtered_58641.txt").write_text(
        "\n".join(keywords) + "\n"
    )
    rng = np.random.default_rng(0)
    np.save(
        data / "keyword_idf_safety_filtered_58641.npy",
        rng.uniform(1.0, 5.0, len(keywords)),
    )
    (data / "interpro_29026_to_keywords_58641.csv").write_text(
        'interpro_id,keywords\nIPR000001,"kinase,atp,atp binding"\nIPR000002,"zinc,zinc ion"\n'
    )
    (data / "entry_list_safety_29026.list").write_text(
        "ENTRY_AC\tENTRY_TYPE\tENTRY_NAME\nIPR000001\tDomain\tProtein kinase\nIPR000002\tFamily\tZinc finger\n"
    )
    np.savez(
        data / "hyperplanes_8bit_58641.npz",
        **{str(i): rng.standard_normal((8, len(keywords))) for i in range(8)},
    )
    (data / "uniref90_and_mgnify90_residue_annotations_gt_1k_proteins.csv").write_text(
        ",label,count,label_clean\n1,active site,100,active site\n2,dimer interface,50,dimer interface\n3,Dimer interface (x),20,dimer interface\n"
    )
    return data, keywords, None


def test_function_tokens_follow_the_hash(tmp_path):
    from foldjet.models.design.models.esm3.functions import Annotation, FunctionData

    data, _keywords, _ = _tables(tmp_path)
    tables = FunctionData(tmp_path)
    assert tables.residue_labels in (
        ["active site", "dimer interface"],
        ["dimer interface", "active site"],
    )
    assert tables.residue_labels[0] == "active site"  # 100 against 50 + 20
    function, residue = tables.encode(10, [Annotation("kinase", 3, 6)])
    assert function.shape == (12, 8) and residue.shape == (12, 16)
    assert (function[0] == 0).all() and (function[-1] == 0).all()  # BOS / EOS
    assert (function[[1, 2, 7, 8, 9, 10]] == 3).all()  # <none> outside the annotation
    # one keyword is the unit vector of its index, so each table's bit is the sign of that hyperplane column
    with np.load(data / "hyperplanes_8bit_58641.npz") as table:
        want = [
            4 + int(((table[str(i)][:, 0] >= 0).astype(int) << np.arange(8)).sum())
            for i in range(8)
        ]
    assert function[3].tolist() == want and (function[3:7] == function[3]).all()
    assert (residue == 0).all()  # no residue annotation prompted: all pad, not "none"
    # an InterPro id hashes the max of its keywords' vectors; the same id twice is the same token
    f1, _ = tables.encode(10, [Annotation("IPR000001", 1, 10)])
    f2, _ = tables.encode(
        10, [Annotation("IPR000001", 1, 5), Annotation("IPR000001", 4, 10)]
    )
    assert (f1 == f2).all() and (f1[1:-1] > 3).all()
    with pytest.raises(ValueError, match="unknown label"):
        tables.encode(10, [Annotation("not a label", 1, 2)])
    with pytest.raises(ValueError, match="invalid range"):
        tables.encode(10, [Annotation("kinase", 3, 11)])


def test_residue_annotations_are_a_bag_and_decode_back(tmp_path):
    from foldjet.models.design.models.esm3.functions import Annotation, FunctionData

    _tables(tmp_path)
    tables = FunctionData(tmp_path)
    function, residue = tables.encode(
        30, [Annotation("active site", 5, 14), Annotation("dimer interface", 10, 14)]
    )
    assert (function == 0).all()
    assert residue[5, 0] == tables.residue_index["active site"] and residue[5, 1] == 0
    assert sorted(residue[10, :2].tolist()) == sorted(
        [tables.residue_index["active site"], tables.residue_index["dimer interface"]]
    )
    assert residue[1, 0] == 3 and residue[20, 0] == 3  # <none> at unannotated positions
    found = tables.decode_residue_annotations(residue)
    assert {(a.label, a.start, a.end) for a in found} == {
        ("active site", 5, 14),
        ("dimer interface", 10, 14),
    }


def test_parse_annotation():
    from foldjet.models.design.models.esm3.functions import Annotation, parse_annotation

    assert parse_annotation("12-60=IPR000719") == Annotation("IPR000719", 12, 60)
    assert parse_annotation("7=active site") == Annotation("active site", 7, 7)
    with pytest.raises(ValueError, match="START-END=LABEL"):
        parse_annotation("kinase")


def test_tiny_trunk_reads_function_and_residue_tokens():
    from foldjet.models.design.models.esm3.model import ESM3, build_prompt

    torch.manual_seed(1)
    model = ESM3(d_model=64, n_heads=4, v_heads=4, n_layers=2).eval()
    length = 9
    seq = torch.randint(4, 24, (1, length))
    seq[0, 0], seq[0, -1] = C.SEQUENCE_BOS, C.SEQUENCE_EOS
    struct = torch.full_like(seq, C.STRUCTURE_MASK)
    zeros = torch.zeros_like(seq)
    function = torch.randint(4, 260, (1, length, 8))
    residue = torch.zeros(1, length, 16, dtype=torch.long)
    residue[0, 2, :3] = torch.tensor([5, 9, 5])
    with torch.no_grad():
        none = model.logits(build_prompt(seq, struct, zeros, zeros, None), "sequence")
        pads = model.logits(
            build_prompt(
                seq,
                struct,
                zeros,
                zeros,
                None,
                function=torch.zeros_like(function),
                residue=torch.zeros_like(residue),
            ),
            "sequence",
        )
        full = model.logits(
            build_prompt(
                seq, struct, zeros, zeros, None, function=function, residue=residue
            ),
            "function",
        )
        embedded = model.embed(
            build_prompt(
                seq, struct, zeros, zeros, None, function=function, residue=residue
            )
        )
        without = model.embed(build_prompt(seq, struct, zeros, zeros, None))
    assert torch.allclose(
        none, pads, atol=1e-6
    )  # an all-pad prompt is the unprompted track
    assert full.shape == (1, length, 8, 260)
    enc = model.encoder
    by_hand = (
        torch.cat([e(function[..., k]) for k, e in enumerate(enc.function_embed)], -1)
        - model._function_pad
    )
    by_hand[0, 2] += (
        enc.residue_embed.weight[5] * 2 + enc.residue_embed.weight[9]
    )  # a bag: sum, repeats counted
    assert torch.allclose(embedded - without, by_hand, atol=1e-5)


def test_a_complex_round_trips_through_the_writers_and_the_reader(tmp_path):
    from foldjet.models.design.models.esm3 import io as esm_io

    rng = np.random.default_rng(3)
    sequence = "ACDEF|GHIK"
    backbone = rng.normal(size=(len(sequence), 4, 3)).astype(np.float32) * 5
    plddt = np.linspace(0.5, 0.9, len(sequence)).astype(np.float32)
    text = esm_io.pdb_text(backbone, sequence, plddt)
    # written by foldjet.data.structure's own writer: no TER records, the chains are told apart by their chain id
    assert "TER" not in text and text.endswith("END\n")
    path = tmp_path / "complex.pdb"
    path.write_text(text + "")
    coords, letters, chains = esm_io.read_complex(path, "all")
    assert letters == sequence and chains == ["A", "B"]
    assert np.isnan(coords[5]).all()  # the break row
    keep = [i for i, c in enumerate(sequence) if c != "|"]
    assert np.allclose(coords[keep], backbone[keep, :3], atol=1e-3)
    only_b, letters_b, _ = esm_io.read_complex(path, "B")
    assert letters_b == "GHIK" and only_b.shape == (4, 3, 3)
    assert (
        esm_io.read_complex(path, None)[1] == "ACDEF"
    )  # the first chain, as the release's from_pdb detects
    cif = esm_io.cif_text(backbone, sequence, plddt, name="t")
    assert len([line for line in cif.splitlines() if line.startswith("ATOM")]) == 4 * 9
    assert "_atom_site.B_iso_or_equiv" in cif and "90.00" in cif
    from foldjet.data.structure import read_structure_file

    cif_path = tmp_path / "complex.cif"
    cif_path.write_text(cif)
    atoms = read_structure_file(cif_path)
    assert len(atoms) == 4 * 9 and set(atoms.chain_id.tolist()) == {"A", "B"}
    assert np.allclose(atoms.coord[:4], backbone[0], atol=1e-3)


def test_unresolved_atoms_stay_as_nan_rows(tmp_path):
    from foldjet.models.design.models.esm3 import io as esm_io

    backbone = np.arange(3 * 4 * 3, dtype=np.float32).reshape(3, 4, 3)
    text = esm_io.pdb_text(backbone, "AGS", None)
    lines = [
        line
        for line in text.splitlines()
        if not (line[12:16].strip() == "CA" and line[22:26].strip() == "2")
    ]  # residue 2 has no CA
    lines.insert(
        -1,
        "HETATM  999  N   MSE A  77      1.000   2.000   3.000  1.00  0.00           N",
    )  # before the END record
    path = tmp_path / "gap.pdb"
    path.write_text("\n".join(lines) + "\n")
    coords, letters = esm_io.read_backbone(path, "A")
    assert letters == "AGS" and coords.shape == (
        3,
        3,
        3,
    )  # the residue without CA is kept, the HETATM one is not
    assert np.isnan(coords[1, 1]).all() and np.isfinite(coords[1, 0]).all()


# ---------------------------------------------------------------------------------------------- loading and the TF32 block
def test_decoder_checkpoint_is_mapped_and_widened_as_stored(tmp_path):
    """A checkpoint stored in bf16 loads memory-mapped into a network built on the target device, widened to fp32 (the VQ-VAE networks are fp32)."""
    from foldjet.models.design.models.esm3 import vqvae

    torch.manual_seed(0)

    def make():
        return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.LayerNorm(16))

    source = make()
    path = tmp_path / "net.pth"
    torch.save({k: v.to(torch.bfloat16) for k, v in source.state_dict().items()}, path)
    state = vqvae.read_state(str(path))
    net = vqvae._load(make, str(path), "cpu", state)
    for name, value in net.state_dict().items():
        assert value.dtype == torch.float32
        assert torch.equal(value, source.state_dict()[name].to(torch.bfloat16).float())
    assert not any(p.requires_grad for p in net.parameters())


def test_tf32_block_restores_the_flag_for_nested_and_concurrent_users():
    from foldjet.models.design.models.esm3.model import tf32_matmul

    before = torch.backends.cuda.matmul.allow_tf32
    with tf32_matmul():
        assert torch.backends.cuda.matmul.allow_tf32
        with tf32_matmul():
            assert torch.backends.cuda.matmul.allow_tf32
        assert torch.backends.cuda.matmul.allow_tf32  # the outer user still holds it
    assert torch.backends.cuda.matmul.allow_tf32 == before


def test_prepare_captures_every_track_for_the_shapes_generate_groups_the_designs_into():
    from foldjet.models.design.models.esm3.generate import Design, Esm3

    model = object.__new__(Esm3)
    model.use_graph = True
    calls = []
    model._graph_for = lambda *args: calls.append(args)
    designs = [
        Design(length=60),
        Design(length=60),
        Design(length=60),
        Design(length=100),
        Design(length=62),
    ]
    assert Esm3._groups(designs, 2) == [[0, 1], [2, 4], [3]]
    model.prepare(designs, ("sequence", "structure"), batch_size=2)
    assert calls == [
        (2, 64, "sequence", False, True, False, False),
        (2, 64, "structure", False, True, False, False),
        (2, 64, "sequence", False, True, False, False),
        (2, 64, "structure", False, True, False, False),
        (1, 104, "sequence", False, True, False, False),
        (1, 104, "structure", False, True, False, False),
    ]
    calls.clear()
    model.prepare(
        designs, ("sequence", "structure"), batch_size=2, tight=False
    )  # the whole 64-token bucket: the widths the bucket gives
    assert [c[1] for c in calls] == [64, 64, 64, 64, 128, 128]
    calls.clear()
    model.prepare(designs, ("sequence",), batch_size=2)  # one track: nothing to move
    model.use_graph = False
    model.prepare(
        designs, ("sequence", "structure"), batch_size=2
    )  # eager: nothing is captured
    assert calls == []
