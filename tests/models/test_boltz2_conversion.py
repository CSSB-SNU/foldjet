"""The Boltz-2 converter's own layouts, on synthetic tensors.

The full conversion is checked against the locked blob by
``tools/checkpoints/compare_conversion.py boltz2`` (needs the release).
"""

from __future__ import annotations

import numpy as np

from foldjet.models.checkpoints import converters
from foldjet.models.checkpoints.converters import boltz2


def _random(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def test_registered():
    assert converters.REGISTRY["boltz2"] == "boltz2"
    assert converters.converter("boltz2") is boltz2.convert


def test_restype_is_foldjet_order_without_pad_and_unknown_dna():
    assert len(boltz2.RESTYPE) == 31
    assert sorted(boltz2.RESTYPE.tolist()) == list(range(1, 32))  # no pad 0, DN 32
    assert boltz2.RESTYPE[0] == 2  # ALA
    assert boltz2.RESTYPE[20] == 22  # UNK
    assert boltz2.RESTYPE[21] == 1  # gap
    assert boltz2.RESTYPE[22] == 23  # RNA A
    assert boltz2.RESTYPE[26] == 28  # DNA A
    assert boltz2.RESTYPE[30] == 27  # unknown nucleic <- RNA N


def test_restype_columns_keep_extra_columns():
    w = np.arange(2 * 34, dtype=np.float32).reshape(2, 34)
    out = boltz2.restype_columns(w, extra=1)
    assert out.shape == (2, 32)
    np.testing.assert_array_equal(out[:, :31], w[:, boltz2.RESTYPE])
    np.testing.assert_array_equal(out[:, 31], w[:, 33])


def test_msa_rows_zero_the_mask_class():
    w = _random(4, 36)
    out = boltz2._msa_rows(w)
    assert out.shape == (35, 4)
    np.testing.assert_array_equal(out[:31], w[:, boltz2.RESTYPE].T)
    assert not out[31].any()
    np.testing.assert_array_equal(out[32:], w[:, 33:].T)


def _triangle_state(prefix: str, c: int = 4) -> dict[str, np.ndarray]:
    state = {
        f"{prefix}.p_in.weight": _random(2 * c, c, seed=1),
        f"{prefix}.g_in.weight": _random(2 * c, c, seed=2),
        f"{prefix}.p_out.weight": _random(c, c, seed=3),
        f"{prefix}.g_out.weight": _random(c, c, seed=4),
    }
    for leaf in ("norm_in", "norm_out"):
        state[f"{prefix}.{leaf}.weight"] = _random(c)
        state[f"{prefix}.{leaf}.bias"] = _random(c)
    return state


def test_block_fused_triangle_is_interleaved_and_incoming_swaps():
    c = 4
    state = _triangle_state("t", c)
    p = state["t.p_in.weight"]
    out_ = boltz2.triangle_multiplication(state, "t", outgoing=True)
    in_ = boltz2.triangle_multiplication(state, "t", outgoing=False)
    projection = out_["projection/weights"]
    assert projection.shape == (c, 2 * c)
    np.testing.assert_array_equal(projection[:, 0::2], p[:c].T)
    np.testing.assert_array_equal(projection[:, 1::2], p[c:].T)
    np.testing.assert_array_equal(in_["projection/weights"][:, 0::2], p[c:].T)
    np.testing.assert_array_equal(
        in_["gate/weights"][:, 1::2], state["t.g_in.weight"][:c].T
    )
    np.testing.assert_array_equal(
        out_["output_projection/weights"], state["t.p_out.weight"].T
    )


def _adaln(prefix: str, c: int) -> dict[str, np.ndarray]:
    return {
        f"{prefix}.s_norm.weight": _random(c, seed=5),
        f"{prefix}.s_scale.weight": _random(c, c, seed=6),
        f"{prefix}.s_scale.bias": _random(c, seed=7),
        f"{prefix}.s_bias.weight": _random(c, c, seed=8),
    }


def test_conditioned_transition_gates_on_the_first_half():
    c, hidden = 4, 6
    state = {
        **_adaln("x.adaln", c),
        "x.swish_gate.0.weight": _random(2 * hidden, c, seed=1),
        "x.a_to_b.weight": _random(hidden, c, seed=2),
        "x.b_to_a.weight": _random(c, hidden, seed=3),
        "x.output_projection.0.weight": _random(c, c, seed=4),
        "x.output_projection.0.bias": _random(c, seed=9),
    }
    out = boltz2.conditioned_transition(state, "x", "L")
    gate = state["x.swish_gate.0.weight"]
    up = out["Lffw_transition1/weights"]
    np.testing.assert_array_equal(up[:, :hidden], gate[hidden:].T)
    np.testing.assert_array_equal(up[:, hidden:], gate[:hidden].T)
    np.testing.assert_array_equal(
        out["Lffw_a_to_b/weights"], state["x.a_to_b.weight"].T
    )
    assert "Lffw_single_cond_layer_norm/offset" not in out
    assert set(out) >= {
        "Lffw_single_cond_scale/bias",
        "Lffw_transition2/weights",
        "Lffw_adaptive_zero_cond/bias",
    }


def _atom_encoder_state(prefix: str, c: int = 8, p: int = 4) -> dict:
    state = {
        f"{prefix}.embed_atom_features.weight": _random(c, 388, seed=1),
        f"{prefix}.embed_atom_features.bias": _random(c, seed=2),
        f"{prefix}.embed_atompair_ref_pos.weight": _random(p, 3, seed=3),
        f"{prefix}.embed_atompair_ref_dist.weight": _random(p, 1, seed=4),
        f"{prefix}.embed_atompair_mask.weight": _random(p, 1, seed=5),
        f"{prefix}.c_to_p_trans_q.1.weight": _random(p, c, seed=6),
        f"{prefix}.c_to_p_trans_k.1.weight": _random(p, c, seed=7),
    }
    for leaf in ("p_mlp.1", "p_mlp.3", "p_mlp.5"):
        state[f"{prefix}.{leaf}.weight"] = _random(p, p, seed=8)
    return state


def test_atom_features_split_negate_offsets_and_duplicate():
    state = _atom_encoder_state("e")
    out = boltz2.atom_features(state, "e", "d/x_")
    fused = state["e.embed_atom_features.weight"]
    np.testing.assert_array_equal(out["d/x_embed_ref_pos/weights"], fused[:, :3].T)
    np.testing.assert_array_equal(out["d/x_embed_ref_charge/weights"], fused[:, 3:4].T)
    np.testing.assert_array_equal(
        out["d/x_embed_ref_element/weights"], fused[:, 4:132].T
    )
    np.testing.assert_array_equal(
        out["d/x_embed_ref_atom_name/weights"], fused[:, 132:].T
    )
    assert not out["d/x_embed_ref_mask/weights"].any()
    np.testing.assert_array_equal(
        out["d/x_embed_atom_features_bias"], state["e.embed_atom_features.bias"]
    )
    offsets = out["d/x_embed_pair_offsets/weights"]
    np.testing.assert_array_equal(offsets, -state["e.embed_atompair_ref_pos.weight"].T)
    for name in (
        "embed_pair_offsets",
        "embed_pair_distances",
        "single_to_pair_cond_row",
    ):
        np.testing.assert_array_equal(
            out[f"d/x_{name}/weights"], out[f"d/x_{name}_1/weights"]
        )


def test_diffusion_atom_pair_norm_scale_folds_into_projection():
    heads, width, count = 2, 3, 2
    proj = "pz"
    state = {}
    for i in range(count):
        state[f"{proj}.{i}.0.weight"] = _random(width, seed=10 + i)
        state[f"{proj}.{i}.1.weight"] = _random(heads, width, seed=20 + i)
    out = boltz2.folded_pair_bias(state, proj, count)
    np.testing.assert_array_equal(
        out["pair_input_layer_norm/scale"], np.ones(width, np.float32)
    )
    folded = out["pair_logits_projection/weights"]
    assert folded.shape == (width, count, heads)
    z = _random(width, seed=99)  # a normalised pair entry
    for i in range(count):
        scale, linear = state[f"{proj}.{i}.0.weight"], state[f"{proj}.{i}.1.weight"]
        np.testing.assert_allclose(z @ folded[:, i], linear @ (scale * z), rtol=1e-6)


def test_token_logits_tile_every_atom_slot():
    w = _random(5, 3)  # [bins, c]
    out = boltz2._token_logits(w)
    assert out.shape == (3, boltz2.CONFIDENCE_ATOMS, 5)
    for slot in range(boltz2.CONFIDENCE_ATOMS):
        np.testing.assert_array_equal(out[:, slot], w.T)
