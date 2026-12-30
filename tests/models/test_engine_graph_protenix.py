"""The Protenix lineage (protenix1, protenix2, opendde, mol1): engine classes.

Parity with the dense released-layout graph.

The dense graph (``spec_for(family)``) is the released layout the Haiku loader fills;
the engine graph is what a ported family runs. Both are built on CPU in fp32 with the
same random weights, the weights pass through the converter
(``miniworld.convert_state``), and every piece the engine graph holds as an engine
class is compared with the dense piece it replaces:

* protenix1: AF3 widths, the template stack widened only in its triangle
  multiplication (hidden 128 on pair 64, 4 heads x 32),
* protenix2: pair 256, 8 heads, ``TokenDiT`` / ``AtomDiT`` key ``protenix_v2`` (the
  triangle classes have no such key: ``protenix``),
* opendde: pair 384, 12 heads, the Boltz-style MSA block order, the structural-token
  refiner's ``extra_pair_bias``.
* opendde-v2: the same at single and pair 512, 16 heads, a 256-wide diffusion pair and
  512-wide diffusion single, plus the distance-constraint embedder.
* mol1: pair 448, 14 heads, MSA 192; its trunk leads with PairMixer blocks (no triangle
  attention) at 448 and runs its pairformer blocks at 320 behind two projections.

Shared parts of the engine graph (the MSA block parts, the converter rules) are
covered by ``test_engine_graph.py`` for the AF3 family.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from foldjet.models.architectures.af3 import AlphaFold3
from foldjet.models.checkpoints import miniworld
from foldjet.models.checkpoints.legacy import dense_model
from foldjet.models.modules.dense.spec import spec_for
from foldjet.models.modules.engine import graph, modules
from foldjet.models.modules.engine.modules import MODEL_KEYS
from foldjet.models.modules.engine.transformers import AtomDiTStack, TokenDiTStack
from foldjet.runtime.utils import atom_layout

TOLERANCE = {"rtol": 1e-4, "atol": 1e-4}
#: The 512-channel pair (opendde-v2) sums 4/3 as many fp32 terms per output: on CPU one
#: of 147,968 MSA-block pair entries landed 1.08e-4 from the dense block (the same
#: arithmetic in another order). Its absolute tolerance scales with the width.
WIDE_TOLERANCE = {"rtol": 1e-4, "atol": 2e-4}
FAMILIES = ("protenix1", "protenix2", "opendde", "opendde-v2", "mol1")


def small(family: str):
    spec = spec_for(family)
    return replace(
        spec,
        trunk_layers=1,
        pairmixer_layers=min(spec.pairmixer_layers, 1),
        msa_layers=1,
        confidence_layers=1,
        diffusion_blocks=4,
        structural_refiner_layers=1,
    )


def randomise(model: torch.nn.Module, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            noise = torch.randn(p.shape, generator=generator)
            if p.ndim > 1:
                p.copy_(0.08 * noise)
            elif name.endswith("weight") or "scale" in name:
                p.copy_(1.0 + 0.1 * noise)
            else:
                p.copy_(0.05 * noise)


@pytest.fixture(scope="module", params=FAMILIES)
def pair_of_models(request):
    """(dense model, engine model with the dense weights converted into it)."""
    family = request.param
    # the release's exact divisor: the kernels' clamp differs at small row counts
    modules.OPM_COUNT_OFFSET = 1e-3
    try:
        dense = dense_model(
            small(family), num_recycles=1, num_samples=1, diffusion_steps=1
        )
        randomise(dense, 1)
        dense.diffusion_head.fourier_embeddings.register_buffer(
            "weight", torch.randn(256)
        )
        dense.diffusion_head.fourier_embeddings.register_buffer(
            "bias", torch.randn(256)
        )
        engine = AlphaFold3(
            num_recycles=1, num_samples=1, diffusion_steps=1, spec=small(family)
        )
    finally:
        modules.OPM_COUNT_OFFSET = None
    state = miniworld.convert_state(dense.state_dict(), engine)
    fourier = {k: state.pop(k) for k in miniworld.LOOSE}
    engine.load_state_dict(state, strict=True)
    assert set(fourier) == set(miniworld.LOOSE)
    return dense.eval(), engine.eval()


def _pair_inputs(length, d_pair, d_single, seed=0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.ones(length)
    tokens[-3:] = 0
    return {
        "pair": torch.randn(length, length, d_pair, generator=generator),
        "single": torch.randn(length, d_single, generator=generator),
        "seq_mask": tokens,
        "pair_mask": tokens[:, None] * tokens[None, :],
    }


def _valid(x, mask) -> torch.Tensor:
    return x[mask > 0]


def _template_blocks(model) -> torch.nn.Module:
    """The template embedder's pair-stack blocks.

    The fused embedder (protenix) or AF3's single-template embedder (opendde).
    """
    embedding = model.evoformer.template_embedding
    if hasattr(embedding, "tmpl_pairformer"):
        return embedding.tmpl_pairformer
    return embedding.single_template_embedding.template_embedding_iteration


# ---------------------------------------------------------------------------- the port
def test_the_family_is_ported():
    assert set(FAMILIES) <= set(MODEL_KEYS)


def test_the_graph_holds_engine_classes_with_engine_keys(pair_of_models):
    dense, engine = pair_of_models
    keys = set(engine.state_dict())
    assert "evoformer.trunk_pairformer.0.tri_multi_outgoing.to_left.weight" in keys
    assert "evoformer.trunk_pairformer.0.tri_atten_starting.to_bias.weight" in keys
    assert "evoformer.msa_stack.0.msa_attention1.ln_pair.weight" in keys
    assert "diffusion_head.transformer.blocks.3.attention.to_bias.weight" in keys
    assert "diffusion_head.pair_transition_0.squeeze.weight" in keys
    # Protenix's atom blocks chain the K / V AdaLN (the key / value norm reads the
    # query's output): one ``ada_ln_kv`` per block
    assert (
        "evoformer_conditioning.atom_transformer_encoder.blocks.2."
        "attention.ada_ln_kv.to_scale.weight"
    ) in keys
    assert not any(
        "pair_logits_projection" in k or "pair_input_layer_norm" in k for k in keys
    )
    assert all(p.dtype == torch.float32 for p in engine.parameters())
    assert isinstance(engine.diffusion_head.transformer, TokenDiTStack)
    assert isinstance(
        engine.diffusion_head.atom_cross_att_decoder.atom_transformer_decoder,
        AtomDiTStack,
    )
    assert (
        engine.diffusion_head.atom_cross_att_decoder.atom_transformer_decoder.blocks[
            0
        ].kv_norm
        == "chained"
    )
    assert (
        type(engine.diffusion_head.transformer.blocks[0]).__name__ == "TokenDiTProtenix"
    )
    assert (
        type(engine.evoformer.trunk_pairformer[0].tri_atten_starting).__name__
        == "TriangleAttention"
    )  # the transposed ending bias
    assert not any(
        isinstance(m, type(dense.evoformer.trunk_pairformer[0]))
        for m in engine.modules()
    )  # no dense pairformer block is left


def test_the_template_stack_has_its_own_widths(pair_of_models):
    _, engine = pair_of_models
    spec = engine.spec
    block = _template_blocks(engine)[0]
    heads = spec.template_heads or spec.pair_heads
    assert block.config.n_head_tri_attention == heads
    assert (
        block.config.d_hidden_tri_attention * heads
        == (spec.template_qkv_dim or spec.template_channel // heads) * heads
    )
    # the multiplication's hidden width: 128 on a 64-channel template pair for
    # protenix1, the channel count otherwise
    hidden = spec.template_hidden_dim or spec.template_channel
    assert block.tri_multi_outgoing.to_left.weight.shape == (
        hidden,
        spec.template_channel,
    )
    assert (
        block.transition_pair.expand_a.weight.shape[0]
        == spec.template_transition_factor * spec.template_channel
    )


def test_trunk_pairformer_block_matches_dense(pair_of_models):
    dense, engine = pair_of_models
    width = engine.spec.trunk_pair_channel or engine.spec.pair_channel
    x = _pair_inputs(24, width, engine.spec.seq_channel)
    with torch.no_grad():
        want_pair, want_single = dense.evoformer.trunk_pairformer[0](
            x["pair"], x["pair_mask"], x["single"].clone(), x["seq_mask"]
        )
        got_pair, got_single = graph.run_block(
            engine.evoformer.trunk_pairformer[0],
            x["pair"],
            x["pair_mask"],
            x["single"].clone(),
            x["seq_mask"],
        )
    torch.testing.assert_close(
        _valid(got_pair, x["pair_mask"]), _valid(want_pair, x["pair_mask"]), **TOLERANCE
    )
    torch.testing.assert_close(
        _valid(got_single, x["seq_mask"]),
        _valid(want_single, x["seq_mask"]),
        **TOLERANCE,
    )


def test_template_pair_blocks_match_dense_and_take_a_batch_axis(pair_of_models):
    """The template stack (own widths per family), one call for several slots."""
    dense, engine = pair_of_models
    want_block, got_block = _template_blocks(dense)[0], _template_blocks(engine)[0]
    assert got_block.supports_template_batch
    channels = engine.spec.template_channel
    x = _pair_inputs(20, channels, 1)
    slots = torch.randn(3, 20, 20, channels)
    with torch.no_grad():
        want = torch.stack(
            [want_block(slot, pair_mask=x["pair_mask"]) for slot in slots]
        )
        got = graph.run_block(got_block, slots, x["pair_mask"])
    assert got.shape == slots.shape
    torch.testing.assert_close(got[:, :-3, :-3], want[:, :-3, :-3], **TOLERANCE)


def test_confidence_block_takes_samples_in_one_call(pair_of_models):
    dense, engine = pair_of_models
    spec = engine.spec
    x = _pair_inputs(16, spec.pair_channel, spec.seq_channel)
    pairs = torch.randn(2, 16, 16, spec.pair_channel)
    singles = torch.randn(2, 16, spec.seq_channel)
    got_block = engine.confidence_head.confidence_pairformer[0]
    want_block = dense.confidence_head.confidence_pairformer[0]
    assert got_block.supports_sample_batch
    with torch.no_grad():
        want = [
            want_block(pairs[i], x["pair_mask"], singles[i].clone(), x["seq_mask"])
            for i in range(2)
        ]
        got_pair, got_single = graph.run_block(
            got_block, pairs, x["pair_mask"], singles.clone(), x["seq_mask"]
        )
    for i in range(2):
        torch.testing.assert_close(
            got_pair[i][:-3, :-3], want[i][0][:-3, :-3], **TOLERANCE
        )
        torch.testing.assert_close(got_single[i][:-3], want[i][1][:-3], **TOLERANCE)


def test_msa_block_matches_dense(pair_of_models):
    """OpenDDE runs the MSA update before the outer product mean (the Boltz order).

    The Protenix families run the AF3 order.
    """
    dense, engine = pair_of_models
    spec = engine.spec
    assert engine.evoformer.msa_stack[0].msa_first == spec.msa_update_before_opm
    generator = torch.Generator().manual_seed(3)
    x = _pair_inputs(20, spec.pair_channel, 1)
    msa = torch.randn(6, 20, spec.msa_channel, generator=generator)
    msa_mask = (torch.rand(6, 20, generator=generator) > 0.2).float() * x["seq_mask"]
    msa_mask[0] = x["seq_mask"]
    with torch.no_grad():
        want_msa, want_pair = dense.evoformer.msa_stack[0](
            msa.clone(), x["pair"], msa_mask, x["pair_mask"]
        )
        got_msa, got_pair = engine.evoformer.msa_stack[0](
            msa.clone(), x["pair"], msa_mask, x["pair_mask"]
        )
    torch.testing.assert_close(got_msa[:, :-3], want_msa[:, :-3], **TOLERANCE)
    torch.testing.assert_close(
        _valid(got_pair, x["pair_mask"]),
        _valid(want_pair, x["pair_mask"]),
        **(WIDE_TOLERANCE if spec.pair_channel > 384 else TOLERANCE),
    )


def test_diffusion_transformer_and_conditioning_transitions_match_dense(pair_of_models):
    """Per-block pair LayerNorm / projection, ``extra_pair_bias``, the pair transition.

    The pair LayerNorm / projection is released per block; the ``extra_pair_bias`` is
    optional (OpenDDE).
    """
    dense, engine = pair_of_models
    spec = engine.spec
    generator = torch.Generator().manual_seed(5)
    length = 24
    act = torch.randn(2, length, 768, generator=generator)
    single = torch.randn(2, length, spec.seq_channel, generator=generator)
    pair = torch.randn(length, length, spec.diffusion_pair_channel, generator=generator)
    bias = torch.randn(length, length, generator=generator)
    mask = torch.ones(length)
    mask[-3:] = 0
    key_mask = (mask > 0)[None]
    with torch.no_grad():
        for extra in (None, bias):
            want = dense.diffusion_head.transformer(
                act.clone(),
                mask,
                single,
                pair,
                extra_pair_bias=extra,
                key_mask=key_mask,
            )
            got = engine.diffusion_head.transformer(
                act.clone(),
                mask,
                single,
                pair,
                extra_pair_bias=extra,
                key_mask=key_mask,
            )
            torch.testing.assert_close(got[:, :-3], want[:, :-3], **TOLERANCE)
        x = torch.randn(
            length, length, spec.diffusion_pair_channel, generator=generator
        )
        want_t = x + dense.diffusion_head.pair_transition_0(x)
        got_t = engine.diffusion_head.pair_transition_0(x)
    torch.testing.assert_close(got_t, want_t, **TOLERANCE)


def test_structural_refiner_blocks_take_the_expander_bias():
    """OpenDDE's refiner: 8 single heads, pair transition factor 2, the expander bias.

    OpenDDE's refiner is the engine block with 8 single heads and pair transition
    factor 2; the bias reaches every head of its single attention
    (``extra_pair_bias``), exactly as the dense block adds it.
    """
    spec = small("opendde")
    dense_spec = small("opendde")
    modules.OPM_COUNT_OFFSET = None
    dense = dense_model(dense_spec, num_recycles=1, num_samples=1, diffusion_steps=1)
    engine = AlphaFold3(num_recycles=1, num_samples=1, diffusion_steps=1, spec=spec)
    randomise(dense, 4)
    dense.diffusion_head.fourier_embeddings.register_buffer("weight", torch.randn(256))
    dense.diffusion_head.fourier_embeddings.register_buffer("bias", torch.randn(256))
    state = miniworld.convert_state(dense.state_dict(), engine)
    for key in miniworld.LOOSE:
        state.pop(key)
    engine.load_state_dict(state, strict=True)
    keys = set(engine.state_dict())
    assert (
        "evoformer.structural_token_refiner.0.single_attention.to_bias.weight" in keys
    )
    want_block = dense.evoformer.structural_token_refiner[0]
    got_block = engine.evoformer.structural_token_refiner[0]
    assert got_block.config.n_head_single == spec.structural_refiner_heads == 8
    x = _pair_inputs(20, spec.pair_channel, spec.seq_channel, seed=2)
    bias = torch.randn(20, 20, generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        want_pair, want_single = want_block(
            x["pair"],
            x["pair_mask"],
            x["single"].clone(),
            x["seq_mask"],
            extra_pair_bias=bias,
        )
        got_pair, got_single = graph.run_block(
            got_block,
            x["pair"],
            x["pair_mask"],
            x["single"].clone(),
            x["seq_mask"],
            extra_pair_bias=bias,
        )
        _, plain_single = graph.run_block(
            got_block, x["pair"], x["pair_mask"], x["single"].clone(), x["seq_mask"]
        )
    torch.testing.assert_close(
        _valid(got_pair, x["pair_mask"]), _valid(want_pair, x["pair_mask"]), **TOLERANCE
    )
    torch.testing.assert_close(
        _valid(got_single, x["seq_mask"]),
        _valid(want_single, x["seq_mask"]),
        **TOLERANCE,
    )
    assert (got_single - plain_single).abs().max() > 1e-3  # the bias is not a no-op


@pytest.mark.parametrize("atoms", [130, 200])
def test_atom_transformer_matches_dense(pair_of_models, atoms):
    """The windowed atom transformer: chained K / V AdaLN, per-block atom pair norm.

    32 queries against 128 keys slid inside the real atoms (from 128 real atoms the
    dense AF3 mask form and the engine's agree; see ``docs/ENGINE-UNSUPPORTED.md``).
    """
    from foldjet_engine.modules.functional import slide_starts

    dense, engine = pair_of_models
    generator = torch.Generator().manual_seed(7)
    windows = (atoms + 31) // 32
    total = windows * 32
    flat = torch.zeros(total)
    flat[:atoms] = 1
    queries_mask = flat.reshape(windows, 32)
    start = slide_starts(torch.tensor([atoms]), windows, 128)[0]
    index = start[:, None] + torch.arange(128)
    valid = (index >= 0) & (index < atoms)
    gather = atom_layout.GatherInfo(index.clamp(0, total - 1), valid, (windows, 32))
    keys_mask = atom_layout.convert(gather, queries_mask, layout_axes=(-2, -1))
    act = torch.randn(windows, 32, 128, generator=generator) * queries_mask[..., None]
    cond = torch.randn(windows, 32, 128, generator=generator)
    keys_cond = atom_layout.convert(gather, cond, layout_axes=(-3, -2))
    pair = torch.randn(windows, 32, 128, 16, generator=generator)
    want_stack = dense.evoformer_conditioning.atom_transformer_encoder
    got_stack = engine.evoformer_conditioning.atom_transformer_encoder
    with torch.no_grad():
        want = want_stack(
            act.clone(), queries_mask, gather, keys_mask, cond, keys_cond, pair
        )
        got = got_stack(
            act.clone(), queries_mask, gather, keys_mask, cond, keys_cond, pair
        )
    torch.testing.assert_close(
        got * queries_mask[..., None], want * queries_mask[..., None], **TOLERANCE
    )


# ----------------------------------------------------------------------- the converter
def test_the_converter_demands_every_released_key_is_read_or_a_known_discard(
    pair_of_models,
):
    dense, engine = pair_of_models
    state = dict(dense.state_dict())
    state["evoformer.trunk_pairformer.0.surprise.weight"] = torch.zeros(1)
    with pytest.raises(miniworld.ConversionError, match="surprise"):
        miniworld.convert_state(state, engine)
    state = dict(dense.state_dict())
    del state["evoformer.trunk_pairformer.0.pair_transition.transition2.weight"]
    with pytest.raises(KeyError):
        miniworld.convert_state(state, engine)


def test_the_converter_covers_the_templates_and_the_refiner(pair_of_models):
    """Every released key under a converted engine module is read or discarded.

    Nothing of the engine graph is left unset.
    """
    dense, engine = pair_of_models
    state = miniworld.convert_state(dense.state_dict(), engine)
    assert set(state) - set(miniworld.LOOSE) == set(engine.state_dict())
    if engine.spec.structural_tokens:
        assert any(
            k.startswith("evoformer.structural_token_refiner.0.tri_multi_outgoing.")
            for k in state
        )
        assert any(
            k.startswith("evoformer.structural_token_expander.") for k in state
        )  # FoldJet-own: copied through


def test_known_discards_are_offsets_only(pair_of_models):
    """What the converter drops: the softmax-invariant pair LayerNorm offsets.

    MSA PWA, the single attention, every DiT block.
    """
    from foldjet.models.checkpoints.legacy.released import is_discarded

    dense, _ = pair_of_models
    discarded = {
        k
        for k in dense.state_dict()
        if is_discarded(k) and "k_adaptive_layernorm" not in k
    }
    assert "evoformer.msa_stack.0.msa_attention1.pair_norm.bias" in discarded
    assert "evoformer.trunk_pairformer.0.single_pair_logits_norm.bias" in discarded
    assert all(k.endswith(".bias") for k in discarded)


def test_miniworld_file_round_trip(pair_of_models, tmp_path):
    dense, engine = pair_of_models
    family = dense.spec.family
    state = miniworld.convert_state(dense.state_dict(), engine)
    path = tmp_path / "x.miniworld.pt"
    torch.save(
        {
            "format": miniworld.FORMAT,
            "version": miniworld.VERSION,
            "family": family,
            "source": "t",
            "state_dict": state,
        },
        path,
    )
    fresh = AlphaFold3(
        num_recycles=1, num_samples=1, diffusion_steps=1, spec=small(family)
    )
    report = miniworld.load_into(fresh, path, family=family)
    assert report["format_version"] == miniworld.VERSION
    for key, value in engine.state_dict().items():
        torch.testing.assert_close(fresh.state_dict()[key], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="family"):
        miniworld.load_into(fresh, path, family="boltz2")


def test_native_files_are_registered():
    assert miniworld.NATIVE_FILES["protenix1"] == "protenix1.miniworld.pt"
    assert miniworld.NATIVE_FILES["protenix2"] == "protenix2.miniworld.pt"
    assert miniworld.NATIVE_FILES["opendde"] == "opendde.miniworld.pt"
    assert miniworld.NATIVE_FILES["opendde-v2"] == "opendde_v2.miniworld.pt"


def test_protenix2_uses_the_protenix_triangle_key_and_the_v2_dit_keys():
    keys = modules.model_keys("protenix2")
    assert (keys.triangle, keys.token_dit, keys.atom_dit) == (
        "protenix",
        "protenix_v2",
        "protenix_v2",
    )
    assert modules.model_keys("protenix1").triangle == "protenix"
    assert modules.model_keys("opendde").triangle == "opendde"
    # OpenDDE-v2 is the same lineage at 512 channels: the same engine classes.
    assert modules.model_keys("opendde-v2") == modules.model_keys("opendde")


def test_mol1_trunk_pairmixer_and_width_adapters_match_dense():
    """Mol-1's trunk: PairMixer blocks (single track, no triangle attention) at the
    resident pair width, a projection down, the pairformer blocks, a projection up."""
    family = "mol1"
    spec = small(family)
    dense = dense_model(spec, num_recycles=1, num_samples=1, diffusion_steps=1)
    randomise(dense, 2)
    for name in ("weight", "bias"):
        dense.diffusion_head.fourier_embeddings.register_buffer(name, torch.randn(256))
    engine = AlphaFold3(num_recycles=1, num_samples=1, diffusion_steps=1, spec=spec)
    state = miniworld.convert_state(dense.state_dict(), engine)
    for key in miniworld.LOOSE:
        state.pop(key)
    engine.load_state_dict(state, strict=True)
    dense.eval(), engine.eval()
    mixer = engine.evoformer.trunk_pairmixer[0]
    assert mixer.tri_atten_starting is None
    assert mixer.tri_atten_ending is None
    assert mixer.config.d_pair == spec.pair_channel == 448
    former = engine.evoformer.trunk_pairformer[0]
    assert former.config.d_pair == spec.trunk_pair_channel == 320
    assert former.config.n_head_tri_attention == spec.trunk_pair_heads == 10
    assert engine.evoformer.trunk_pair_down.weight.shape == (320, 448)
    assert engine.evoformer.trunk_pair_up.weight.shape == (448, 320)
    x = _pair_inputs(20, spec.pair_channel, spec.seq_channel)

    def trunk(evoformer, run) -> tuple[torch.Tensor, torch.Tensor]:
        pair, single = x["pair"], x["single"].clone()
        for block in evoformer.trunk_pairmixer:
            pair, single = run(block, pair, single)
        pair = evoformer.trunk_pair_down(pair)
        for block in evoformer.trunk_pairformer:
            pair, single = run(block, pair, single)
        return evoformer.trunk_pair_up(pair), single

    with torch.no_grad():
        want_pair, want_single = trunk(
            dense.evoformer,
            lambda b, p, s: b(p, x["pair_mask"], s, x["seq_mask"]),
        )
        got_pair, got_single = trunk(
            engine.evoformer,
            lambda b, p, s: graph.run_block(b, p, x["pair_mask"], s, x["seq_mask"]),
        )
    torch.testing.assert_close(
        _valid(got_pair, x["pair_mask"]), _valid(want_pair, x["pair_mask"]), **TOLERANCE
    )
    torch.testing.assert_close(
        _valid(got_single, x["seq_mask"]),
        _valid(want_single, x["seq_mask"]),
        **TOLERANCE,
    )
