# ruff: noqa: E501, ANN202
"""ESM3 (esm3-sm-open-v1) design model: tokens, schedule, licence gate, a tiny trunk. CPU only, no weights."""

import io

import numpy as np
import pytest
import torch

from foldjet.design.esm3 import constants as C
from foldjet.design.esm3 import frames, licence
from foldjet.design.esm3 import tokens as T
from foldjet.design.esm3.generate import GenerationConfig, num_to_sample, temperatures, top_p_filter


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
    with pytest.raises(PermissionError, match="not acknowledged"):
        licence.require(tmp_path, False, out)
    text = out.getvalue()
    assert "Cambrian Non-Commercial" in text and "MIT" in text and "model card text" in text
    licence.require(tmp_path, True, io.StringIO())


def test_tiny_trunk_forward_and_padding_invariance():
    from foldjet.design.esm3.model import ESM3, build_prompt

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
        plain = model.logits(build_prompt(seq, struct, zeros, zeros, coords), "sequence")
        pad = 6
        real = torch.arange(length + pad)[None] < length
        pseq = torch.nn.functional.pad(seq, (0, pad), value=C.SEQUENCE_PAD)
        pst = torch.nn.functional.pad(struct, (0, pad), value=C.STRUCTURE_PAD)
        pz = torch.zeros_like(pseq)
        pco = torch.nn.functional.pad(coords, (0, 0, 0, 0, 0, pad), value=float("inf"))
        padded = model.logits(build_prompt(pseq, pst, pz, pz, pco, real=real), "sequence")
    assert plain.shape == (1, length, 64)
    assert torch.allclose(plain, padded[:, :length], atol=1e-4)
