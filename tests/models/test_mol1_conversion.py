"""Mol-1's converter: its PairMixer trunk blocks and the release-layout checks.

The full key map is checked by converting the release (strict in both
directions: ``haiku.import_jax_weights_`` and ``miniworld.convert_state``);
this checks, without weights, that the PairMixer records the converter writes
are exactly the ones the dense graph's PairMixer stack asks for.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from foldjet.models.checkpoints.converters import mol1
from foldjet.models.modules.dense.spec import SPECS, spec_for

C, S, HEADS = 8, 6, 2


def _block(prefix: str, *, attention: bool) -> dict[str, np.ndarray]:
    """Build a Protenix-named block at toy widths (PairMixer without ``attention``)."""
    rng = np.random.default_rng(0)
    out: dict[str, np.ndarray] = {}

    def put(name: str, *shape: int) -> None:
        out[f"{prefix}.{name}"] = rng.standard_normal(shape).astype(np.float32)

    for tri in ("tri_mul_out", "tri_mul_in"):
        for leaf in ("linear_a_p", "linear_a_g", "linear_b_p", "linear_b_g"):
            put(f"{tri}.{leaf}.weight", C, C)
        put(f"{tri}.linear_g.weight", C, C)
        put(f"{tri}.linear_z.weight", C, C)
        for norm in ("layer_norm_in", "layer_norm_out"):
            put(f"{tri}.{norm}.weight", C)
            put(f"{tri}.{norm}.bias", C)
    if attention:
        for tri in ("tri_att_start", "tri_att_end"):
            put(f"{tri}.layer_norm.weight", C)
            put(f"{tri}.layer_norm.bias", C)
            put(f"{tri}.linear.weight", HEADS, C)
            for leaf in ("linear_q", "linear_k", "linear_v", "linear_o", "linear_g"):
                put(f"{tri}.mha.{leaf}.weight", C, C)
    for track, width in (("pair_transition", C), ("single_transition", S)):
        put(f"{track}.layernorm1.weight", width)
        put(f"{track}.layernorm1.bias", width)
        put(f"{track}.linear_no_bias_a.weight", 4 * width, width)
        put(f"{track}.linear_no_bias_b.weight", 4 * width, width)
        put(f"{track}.linear_no_bias.weight", width, 4 * width)
    apb = "attention_pair_bias"
    put(f"{apb}.layernorm_a.weight", S)
    put(f"{apb}.layernorm_a.bias", S)
    put(f"{apb}.attention.linear_q.weight", S, S)
    put(f"{apb}.attention.linear_q.bias", S)
    for leaf in ("linear_k", "linear_v", "linear_o", "linear_g"):
        put(f"{apb}.attention.{leaf}.weight", S, S)
    put(f"{apb}.layernorm_z.weight", C)
    put(f"{apb}.layernorm_z.bias", C)
    put(f"{apb}.linear_nobias_z.weight", HEADS, C)
    return out


def _dense_records(scope: str) -> set[str]:
    from foldjet.models.checkpoints.legacy import dense_model, haiku

    with torch.device("meta"):
        model = dense_model(SPECS["mol1"])
    flat = haiku._process_translations_dict(
        d=haiku.get_translation_dict(model), _key_prefix=""
    )
    prefix = f"evoformer/__layer_stack_no_per_layer_{scope}/"
    return {k.removeprefix(prefix) for k in flat if k.startswith(prefix)}


def test_spec_is_protenix2_widened_with_a_pairmixer_trunk():
    spec, base = spec_for("mol1"), spec_for("protenix2")
    assert (spec.pair_channel, spec.pair_heads, spec.msa_channel) == (448, 14, 192)
    assert spec.diffusion_pair_channel == 448
    assert (spec.pairmixer_layers, spec.trunk_layers) == (8, 40)
    assert (spec.trunk_pair_channel, spec.trunk_pair_heads) == (320, 10)
    for field in ("transposed_column_pair_bias", "recycle_mc_dropout", "template"):
        assert getattr(spec, field) == getattr(base, field)
    assert spec_for("mol1", "exact").random_ref_pose


def test_pairmixer_records_are_the_dense_graph_s():
    state = _block("pairformer_stack.blocks.0", attention=False)
    written = set(mol1.pairmixer_block(state, "pairformer_stack.blocks.0"))
    prefix = "trunk_pairmixer/"
    wanted = {
        k.removeprefix(prefix) for k in _dense_records("1") if k.startswith(prefix)
    }
    assert written == wanted
    assert not any("pair_attention" in k for k in written)


def test_trunk_scopes_follow_the_msa_stack():
    names = {k.split("/", 1)[0] for k in _dense_records("1")} | {
        k.split("/", 1)[0] for k in _dense_records("2")
    }
    assert names == {"trunk_pairmixer", "trunk_pairformer"}


def test_dimensions_refuse_a_pairmixer_after_a_pairformer_block():
    state = {
        **_block("pairformer_stack.blocks.0", attention=True),
        **_block("pairformer_stack.blocks.1", attention=False),
    }
    state["linear_no_bias_sinit.weight"] = np.zeros((S, 1), np.float32)
    with pytest.raises(ValueError, match="not all ahead"):
        mol1.dimensions(state)
