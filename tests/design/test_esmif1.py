"""ESM-IF1 inverse folding: the inputs the original builds, the licence notice, and a tiny random-init model's sampler.

CPU only, no weights: the parity with the released model is ``docs/guides/DESIGN.md``'s own check.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch

pytest.importorskip("foldjet_engine.modules.esm_if1")

from foldjet.models.design.models.esmif1 import backbone_of
from foldjet.models.design.models.esmif1.core import CHAIN_GAP, bucket_length, pack
from foldjet.models.design.models.esmif1.generate import Sampler, score
from foldjet.models.design.shared import terms


def _chain(length, seed, letters="ACDEFGHIKLMNPQRSTVWY") -> tuple:
    rng = np.random.default_rng(seed)
    coords = rng.normal(scale=4.0, size=(length, 3, 3)).astype(np.float32)
    sequence = "".join(letters[i] for i in rng.integers(0, len(letters), length))
    return coords, sequence


def _tiny_model():
    from foldjet_engine.modules.esm_if1 import ESMIF1, ESMIF1Config

    config = ESMIF1Config(
        embed_dim=32,
        layers=2,
        heads=2,
        ffn_dim=32,
        top_k_neighbors=4,
        node_scalar=32,
        node_vector=8,
        edge_scalar=8,
        edge_vector=1,
        gvp_layers=1,
    )
    torch.manual_seed(0)
    return ESMIF1(config).eval().requires_grad_(False)


def test_a_complex_is_concatenated_as_the_original_does_it():
    """``backbone_of``: the target chain first, ``CHAIN_GAP`` NaN rows, then the context chains."""
    chains = {"A": _chain(7, 1), "B": _chain(5, 2), "C": _chain(3, 3)}
    backbone = backbone_of(chains, "B", name="x")

    assert backbone.target_length == 5
    assert backbone.sequence == chains["B"][1]
    assert backbone.length == 5 + (CHAIN_GAP + 7) + (CHAIN_GAP + 3)
    assert np.allclose(backbone.coords[:5], chains["B"][0])
    assert np.isnan(backbone.coords[5 : 5 + CHAIN_GAP]).all()  # the gap rows
    assert np.allclose(
        backbone.coords[5 + CHAIN_GAP : 5 + CHAIN_GAP + 7], chains["A"][0]
    )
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
    assert torch.isinf(
        coords[0, 0]
    ).all()  # the original's two legacy rows, around the backbone
    assert torch.isinf(coords[0, backbone.length + 1]).all()
    assert torch.isnan(coords[0, backbone.length + 2 :]).all()


def test_the_licence_notice_is_printed_and_nothing_has_to_be_accepted():
    """ESM-IF1's weights are MIT: the notice is shown on load, no flag is required (foldjet.models.design.shared.terms)."""
    stream = io.StringIO()
    terms.require(
        "esmif1", accepted=False, stream=stream
    )  # does not raise: nothing to accept
    text = stream.getvalue()
    assert "MIT" in text
    assert "esm_if1_gvp4_t16_142M_UR50" in text
    assert not terms.REGISTRY["esmif1"].accept_required


def test_the_sampler_returns_one_row_per_sample_of_the_target_length():
    """Shapes only: an untrained model draws special tokens too, which decode as their names."""
    model = _tiny_model()
    chains = {"A": _chain(12, 6), "B": _chain(6, 7)}
    backbone = backbone_of(chains, "A")
    designs = Sampler(model, precision="fp32", graph=False).sample(
        [backbone], num=3, seed=0
    )[0]

    assert len(designs) == 3
    for design in designs:
        assert design.token_nll.shape == (backbone.target_length,)
        assert np.isfinite(design.token_nll).all()
        assert 0.0 <= design.recovery <= 1.0
        assert design.negative_log_likelihood == pytest.approx(
            float(design.token_nll.mean()), abs=1e-6
        )


def test_the_same_seed_gives_the_same_designs_and_argmax_repeats_itself():
    model = _tiny_model()
    backbone = backbone_of({"A": _chain(10, 8)}, "A")
    sampler = Sampler(model, precision="fp32", graph=False)

    first = sampler.sample([backbone], num=2, seed=3)[0]
    again = sampler.sample([backbone], num=2, seed=3)[0]
    assert [d.sequence for d in first] == [d.sequence for d in again]

    greedy = sampler.sample([backbone], num=1, argmax=True)[0][0].sequence
    assert (
        greedy
        == sampler.sample([backbone], num=1, argmax=True, temperature=0.5)[0][
            0
        ].sequence
    )  # a draw-free step


def test_the_decoder_and_the_scorer_agree_on_the_same_sequence():
    """A run whose positions are all fixed writes that sequence, and its per-token likelihoods are the scorer's.

    The incremental decode (cached keys and values, one position per step) and the teacher-forced pass are the
    same arithmetic on the same tokens, so the two must agree.
    """
    model = _tiny_model()
    backbone = backbone_of({"A": _chain(11, 9), "B": _chain(5, 10)}, "A")
    design = Sampler(model, precision="fp32", graph=False).sample(
        [backbone], num=1, seed=1, fixed=[backbone.sequence]
    )[0][0]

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


def _reference_draws(model, backbone, num, seed) -> list[str]:
    """The sampler's contract written out (eager, no graph, no pipelining): sample ``i`` takes ``argmax(logits + g_i)`` with Gumbel noise ``g_i``
    drawn from ``sample_generator(seed, i, device, "draw")`` as one ``[cache, vocabulary]`` uniform, one decoder step per position."""
    from foldjet_engine.modules.esm_if1.alphabet import CATH, decode

    from foldjet.models.design.generation.sequence_base import round_up as _round
    from foldjet.runtime.utils import seed as seeding

    c = model.config
    steps, cache = backbone.target_length, _round(backbone.target_length + 1)
    coords, confidence, padding = pack([backbone], "cpu")
    encoded = model.encoder(coords, padding, confidence)
    k, v = model.decoder.cross_cache(encoded)
    uniform = torch.stack(
        [
            torch.empty(cache, c.vocabulary).uniform_(
                generator=seeding.sample_generator(seed, i, "cpu", "draw")
            )
            for i in range(num)
        ]
    )
    gumbel = -torch.log(-torch.log(uniform.clamp(1e-12, 1 - 1e-7)))
    self_k, self_v = model.decoder.new_self_cache(
        num, cache, dtype=torch.float32, device=torch.device("cpu")
    )
    token = torch.full((1, num), CATH, dtype=torch.long)
    out = []
    for position in range(steps):
        logits = model.decoder.step(
            token,
            torch.tensor(position),
            self_k,
            self_v,
            k,
            v,
            (~padding)[:, None, None, :],
        )
        token = (logits + gumbel[:, position].reshape(1, num, -1)).argmax(-1)
        out.append(token.reshape(-1))
    return [decode(row.tolist()) for row in torch.stack(out, 1)]


def test_the_sampler_equals_its_written_out_contract_and_a_pipelined_call_equals_a_sequential_one():
    """Regression for the host-side restructuring (batched read-back, prologue graph, ``submit`` / ``sample_stream``): the drawn sequences stay a
    function of (seed, sample index) and of nothing else, in the order the calls were made."""
    model = _tiny_model()
    backbone = backbone_of({"A": _chain(13, 12), "B": _chain(6, 13)}, "A")
    sampler = Sampler(model, precision="fp32", graph=False)

    got = [d.sequence for d in sampler.sample([backbone], num=5, seed=4)[0]]
    assert got == _reference_draws(model, backbone, 5, 4)

    calls = [{"backbones": [backbone], "num": 3, "seed": s} for s in (1, 2, 3)]
    streamed = [
        [d.sequence for d in result[0]] for result in sampler.sample_stream(iter(calls))
    ]
    assert streamed == [
        [d.sequence for d in sampler.sample(**call)[0]] for call in calls
    ]
    # the draws of a sample do not depend on the batch it ran in
    assert [d.sequence for d in sampler.sample([backbone], num=2, seed=4)[0]] == got[:2]
    assert [
        d.sequence for d in sampler.sample([backbone], num=3, seed=4, first=2)[0]
    ] == got[2:]  # a later batch of the same run (the CLI's --batch)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the CUDA-graph path needs a card"
)
def test_the_graphed_sampler_gives_the_eager_designs():
    model = _tiny_model().cuda()
    backbone = backbone_of({"A": _chain(13, 12), "B": _chain(6, 13)}, "A")
    graphed = Sampler(model, precision="fp32", graph=True)
    eager = Sampler(model, precision="fp32", graph=False)
    for seed in (4, 5):  # the second call replays what the first captured
        a = graphed.sample([backbone], num=5, seed=seed)[0]
        b = eager.sample([backbone], num=5, seed=seed)[0]
        assert [d.sequence for d in a] == [d.sequence for d in b]
        assert np.allclose(
            [d.negative_log_likelihood for d in a],
            [d.negative_log_likelihood for d in b],
            atol=1e-4,
        )
    first = graphed.submit([backbone], num=3, seed=9)
    second = graphed.submit(
        [backbone], num=3, seed=10
    )  # enqueued behind the first before its result is read
    assert [d.sequence for d in second.result()[0]] == [
        d.sequence for d in eager.sample([backbone], num=3, seed=10)[0]
    ]
    assert [d.sequence for d in first.result()[0]] == [
        d.sequence for d in eager.sample([backbone], num=3, seed=9)[0]
    ]
    greedy = graphed.sample([backbone], num=2, argmax=True)[
        0
    ]  # after sampled calls: the graph takes zero noise, not the last draw
    assert (
        greedy[0].sequence
        == greedy[1].sequence
        == eager.sample([backbone], num=1, argmax=True)[0][0].sequence
    )
