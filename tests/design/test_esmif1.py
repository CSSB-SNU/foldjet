# ruff: noqa: E501
"""ESM-IF1 inverse folding: the inputs the original builds, the licence notice, and a tiny random-init model's sampler.

CPU only, no weights: the parity with the released model is ``docs/guides/DESIGN.md``'s own check.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("foldjet_engine.modules.esm_if1")

from foldjet.design import terms
from foldjet.design.esmif1 import backbone_of
from foldjet.design.esmif1.core import CHAIN_GAP, bucket_length, pack
from foldjet.design.esmif1.generate import Sampler, score


def _chain(length, seed, letters="ACDEFGHIKLMNPQRSTVWY") -> tuple:
    rng = np.random.default_rng(seed)
    coords = rng.normal(scale=4.0, size=(length, 3, 3)).astype(np.float32)
    sequence = "".join(letters[i] for i in rng.integers(0, len(letters), length))
    return coords, sequence


def _tiny_model():  # noqa: ANN202 - the engine's class, imported inside (the engine is optional)
    from foldjet_engine.modules.esm_if1 import ESMIF1, ESMIF1Config

    config = ESMIF1Config(embed_dim=32, layers=2, heads=2, ffn_dim=32, top_k_neighbors=4, node_scalar=32, node_vector=8, edge_scalar=8, edge_vector=1, gvp_layers=1)
    torch.manual_seed(0)
    return ESMIF1(config).eval().requires_grad_(False)  # noqa: FBT003 - torch's own positional flag


def test_a_complex_is_concatenated_as_the_original_does_it():
    """``backbone_of``: the target chain first, ``CHAIN_GAP`` NaN rows, then the context chains."""
    chains = {"A": _chain(7, 1), "B": _chain(5, 2), "C": _chain(3, 3)}
    backbone = backbone_of(chains, "B", name="x")

    assert backbone.target_length == 5
    assert backbone.sequence == chains["B"][1]
    assert backbone.length == 5 + (CHAIN_GAP + 7) + (CHAIN_GAP + 3)
    assert np.allclose(backbone.coords[:5], chains["B"][0])
    assert np.isnan(backbone.coords[5 : 5 + CHAIN_GAP]).all()  # the gap rows
    assert np.allclose(backbone.coords[5 + CHAIN_GAP : 5 + CHAIN_GAP + 7], chains["A"][0])
    assert np.isfinite(backbone.coords[~np.isnan(backbone.coords)]).all()


def test_a_backbone_is_packed_into_whole_buckets_and_its_padding_is_masked():
    chains = {"A": _chain(9, 4), "B": _chain(4, 5)}
    backbone = backbone_of(chains, "A")
    rows = bucket_length(backbone.length)

    assert rows % 64 == 0
    assert rows >= backbone.length + 2
    coords, confidence, padding = pack([backbone], "cpu")
    assert coords.shape == (1, rows, 3, 3)
    assert confidence.shape == (1, rows)
    assert padding.shape == (1, rows)
    assert bool(padding[0, -1])  # the tail rows are padding
    assert not bool(padding[0, 0])  # the legacy row before the backbone is not
    assert torch.isinf(coords[0, 0]).all()  # the original's two legacy rows, around the backbone
    assert torch.isinf(coords[0, backbone.length + 1]).all()
    assert torch.isnan(coords[0, backbone.length + 2 :]).all()


def test_the_licence_notice_is_printed_and_nothing_has_to_be_accepted():
    """ESM-IF1's weights are MIT: the notice is shown on load, no flag is required (foldjet.design.terms)."""
    stream = io.StringIO()
    terms.require("esmif1", accepted=False, stream=stream)  # does not raise: nothing to accept
    text = stream.getvalue()
    assert "MIT" in text
    assert "esm_if1_gvp4_t16_142M_UR50" in text
    assert not terms.REGISTRY["esmif1"].accept_required


def test_the_sampler_returns_one_row_per_sample_of_the_target_length():
    """Shapes only: an untrained model draws special tokens too, which decode as their names."""
    model = _tiny_model()
    chains = {"A": _chain(12, 6), "B": _chain(6, 7)}
    backbone = backbone_of(chains, "A")
    designs = Sampler(model, precision="fp32", graph=False).sample([backbone], num=3, seed=0)[0]

    assert len(designs) == 3
    for design in designs:
        assert design.token_nll.shape == (backbone.target_length,)
        assert np.isfinite(design.token_nll).all()
        assert 0.0 <= design.recovery <= 1.0
        assert design.negative_log_likelihood == pytest.approx(float(design.token_nll.mean()), abs=1e-6)


def test_the_same_seed_gives_the_same_designs_and_argmax_repeats_itself():
    model = _tiny_model()
    backbone = backbone_of({"A": _chain(10, 8)}, "A")
    sampler = Sampler(model, precision="fp32", graph=False)

    first = sampler.sample([backbone], num=2, seed=3)[0]
    again = sampler.sample([backbone], num=2, seed=3)[0]
    assert [d.sequence for d in first] == [d.sequence for d in again]

    greedy = sampler.sample([backbone], num=1, argmax=True)[0][0].sequence
    assert greedy == sampler.sample([backbone], num=1, argmax=True, temperature=0.5)[0][0].sequence  # a draw-free step


def test_the_decoder_and_the_scorer_agree_on_the_same_sequence():
    """A run whose positions are all fixed writes that sequence, and its per-token likelihoods are the scorer's.

    The incremental decode (cached keys and values, one position per step) and the teacher-forced pass are the
    same arithmetic on the same tokens, so the two must agree.
    """
    model = _tiny_model()
    backbone = backbone_of({"A": _chain(11, 9), "B": _chain(5, 10)}, "A")
    design = Sampler(model, precision="fp32", graph=False).sample([backbone], num=1, seed=1, fixed=[backbone.sequence])[0][0]

    assert design.sequence == backbone.sequence
    assert design.recovery == 1.0
    scored = score(model, backbone, [backbone.sequence], precision="fp32")[0]
    assert scored.token_log_probability.shape == (backbone.target_length,)
    assert np.allclose(scored.token_log_probability, -design.token_nll, atol=1e-4)
    assert scored.ll_fullseq == pytest.approx(-design.negative_log_likelihood, abs=1e-4)


def test_fixed_positions_are_kept_and_omitted_letters_are_never_drawn():
    model = _tiny_model()
    backbone = backbone_of({"A": _chain(8, 11)}, "A")
    sampler = Sampler(model, precision="fp32", graph=False)

    spec = "AA------"
    design = sampler.sample([backbone], num=1, seed=0, fixed=[spec])[0][0]
    assert design.sequence[:2] == "AA"

    without = sampler.sample([backbone], num=2, seed=0, omit="AC")[0]
    assert all(set(d.sequence).isdisjoint("AC") for d in without)
