"""The in-repo RoseTTAFold3 converter: release checks and RF3-only layouts."""

import numpy as np
import pytest

from foldjet.models.checkpoints.converters import alphabets
from foldjet.models.checkpoints.converters import blocks as b
from foldjet.models.checkpoints.converters import rosettafold3 as rf3
from foldjet.models.modules.dense.spec import SPECS

MODEL = "rosettafold3"


def _matching() -> dict[str, int]:
    spec = SPECS[MODEL]
    return {
        "n_pairformer": spec.trunk_layers,
        "msa_shared": int(spec.msa_shared_block),
        "n_diff_token": spec.diffusion_blocks,
        "c_z": spec.pair_channel,
    }


def test_matching_graph_is_mapped_with_the_spec_msa_layers(tmp_path, monkeypatch):
    state = {"marker": 1}
    written = {}
    monkeypatch.setattr(rf3, "load", lambda _path: state)
    monkeypatch.setattr(rf3, "dimensions", lambda _state: _matching())
    monkeypatch.setattr(
        rf3, "parameters", lambda actual, msa_layers: {"a/b": (actual, msa_layers)}
    )

    def write(path, params) -> object:
        written[path] = params
        return path

    monkeypatch.setattr(rf3, "write_blob", write)
    result = rf3.convert(MODEL, tmp_path / "raw.ckpt", tmp_path)
    assert result == tmp_path / f"{MODEL}.bin.zst"
    assert written[result] == {"a/b": (state, SPECS[MODEL].msa_layers)}


@pytest.mark.parametrize("dimension", ["n_pairformer", "msa_shared", "n_diff_token"])
def test_wrong_checkpoint_is_rejected_before_mapping(dimension, tmp_path, monkeypatch):
    values = _matching()
    values[dimension] = 1 - values[dimension] if dimension == "msa_shared" else 1
    monkeypatch.setattr(rf3, "load", lambda _path: {})
    monkeypatch.setattr(rf3, "dimensions", lambda _state: values)
    monkeypatch.setattr(
        rf3, "parameters", lambda *_a, **_k: pytest.fail("mapped a wrong checkpoint")
    )
    with pytest.raises(ValueError, match=dimension):
        rf3.convert(MODEL, tmp_path / "raw.ckpt", tmp_path)
    assert not (tmp_path / f"{MODEL}.bin.zst").exists()


def test_alphabet_swaps_g_c_against_openfold():
    swapped = rf3.RESTYPE != alphabets.OPENFOLD_RESTYPE
    # FoldJet RNA G/C (23, 24) and DNA DG/DC (27, 28) differ; all else agrees.
    assert np.flatnonzero(swapped).tolist() == [23, 24, 27, 28]
    openfold = alphabets.OPENFOLD_RESTYPE
    assert rf3.RESTYPE[[23, 24]].tolist() == openfold[[24, 23]].tolist()
    assert sorted(rf3.MSA_CLASSES.tolist()) == list(range(32))


def _triangle_state(dim: int = 2, hidden: int = 3) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    state = {}
    for leaf in ("norm_in", "norm_out"):
        state[f"t.{leaf}.weight"] = rng.normal(size=dim).astype(np.float32)
        state[f"t.{leaf}.bias"] = rng.normal(size=dim).astype(np.float32)
    for leaf, rows in (("p_in", 2 * hidden), ("g_in", 2 * hidden)):
        state[f"t.{leaf}.weight"] = rng.normal(size=(rows, dim)).astype(np.float32)
    for leaf in ("p_out", "g_out"):
        state[f"t.{leaf}.weight"] = rng.normal(size=(dim, hidden)).astype(np.float32)
    return state


@pytest.mark.parametrize("outgoing", [True, False])
def test_block_fused_triangle_interleaves_its_halves(outgoing):
    state = _triangle_state()
    out = rf3.triangle_multiplication(state, "t", outgoing=outgoing)
    for scope, leaf in (("projection", "p_in"), ("gate", "g_in")):
        w = state[f"t.{leaf}.weight"]
        a, c = w[:3], w[3:]
        first, second = (a, c) if outgoing else (c, a)
        fused = out[f"{scope}/weights"]  # [in, 2 hidden], a even, b odd
        np.testing.assert_array_equal(fused[:, 0::2], first.T)
        np.testing.assert_array_equal(fused[:, 1::2], second.T)
    np.testing.assert_array_equal(
        out["output_projection/weights"], state["t.p_out.weight"].T
    )


def test_per_atom_logits_are_atom_major_and_padded():
    atoms, bins, c = 3, 2, 4
    w = np.arange(atoms * bins * c, dtype=np.float32).reshape(atoms * bins, c)
    out = rf3._atom_logits(w, bins)
    assert out.shape == (c, rf3.CONFIDENCE_ATOMS, bins)
    for a in range(atoms):
        for k in range(bins):
            np.testing.assert_array_equal(out[:, a, k], w[a * bins + k])
    assert not out[:, atoms:].any()


def _conformer_state(prefix: str, *, tail: bool) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1)
    root = f"{prefix}.process_atom_level_embedding"
    widths = (6, 5, 4, 3, 2)
    state = {}
    for i, layer in enumerate((0, 3, 6, 9)):
        name = f"{root}.process_atom_level_embedding.{layer}"
        shape = (widths[i + 1], widths[i])
        state[f"{name}.weight"] = rng.normal(size=shape).astype(np.float32)
        state[f"{name}.bias"] = rng.normal(size=widths[i + 1]).astype(np.float32)
    head = f"{root}.conformers_to_atom_single_embedding"
    state[f"{head}.0.weight"] = rng.normal(size=(7, 2 * 8)).astype(np.float32)
    if tail:
        state[f"{head}.1.weight"] = rng.normal(size=7).astype(np.float32)
        state[f"{head}.1.bias"] = rng.normal(size=7).astype(np.float32)
    return state


def test_conformer_bias_is_the_mlp_on_zeros():
    state = _conformer_state("enc", tail=False)
    mlp = "enc.process_atom_level_embedding.process_atom_level_embedding"
    x = np.zeros(6, np.float32)
    for layer in (0, 3, 6):
        x = state[f"{mlp}.{layer}.weight"] @ x + state[f"{mlp}.{layer}.bias"]
        x = np.maximum(x, 0)
    x = state[f"{mlp}.9.weight"] @ x + state[f"{mlp}.9.bias"]
    root = "enc.process_atom_level_embedding"
    head = state[f"{root}.conformers_to_atom_single_embedding.0.weight"]
    np.testing.assert_allclose(
        rf3.conformer_embedding_bias(state, "enc"), head @ np.tile(x, 8), rtol=1e-6
    )


def test_conformer_bias_norm_tail_and_absence():
    state = _conformer_state("enc", tail=True)
    bias = rf3.conformer_embedding_bias(state, "enc")
    head = "enc.process_atom_level_embedding.conformers_to_atom_single_embedding.1"
    normed = (bias - state[f"{head}.bias"]) / state[f"{head}.weight"]
    assert bias.dtype == np.float32
    assert abs(float(normed.mean())) < 1e-5
    assert rf3.conformer_embedding_bias({}, "enc") is None


def _diffusion_state(width: int = 8, heads: int = 2, pair: int = 3) -> dict:
    rng = np.random.default_rng(2)
    a = "blk.attention_pair_bias"
    ct = "blk.conditioned_transition_block"
    shapes = {
        f"{a}.to_q.weight": (width, width),
        f"{a}.to_k.weight": (width, width),
        f"{a}.to_v.weight": (width, width),
        f"{a}.to_b.weight": (heads, pair),
        f"{a}.to_g.0.weight": (width, width),
        f"{a}.to_a.weight": (width, width),
        f"{a}.linear_output_project.0.weight": (width, width),
        f"{a}.linear_output_project.0.bias": (width,),
        f"{a}.ln_0.weight": (pair,),
        f"{a}.ln_0.bias": (pair,),
        f"{a}.query_layer_norm.weight": (width,),
        f"{a}.query_layer_norm.bias": (width,),
        f"{a}.key_layer_norm.weight": (width,),
        f"{a}.key_layer_norm.bias": (width,),
        f"{ct}.linear_1.weight": (2 * width, width),
        f"{ct}.linear_2.weight": (2 * width, width),
        f"{ct}.linear_3.weight": (width, 2 * width),
        f"{ct}.linear_output_project.0.weight": (width, width),
        f"{ct}.linear_output_project.0.bias": (width,),
    }
    for ada in (f"{a}.ada_ln_1", f"{ct}.ada_ln"):
        shapes[f"{ada}.ln_s.weight"] = (width,)
        shapes[f"{ada}.to_gain.0.weight"] = (width, width)
        shapes[f"{ada}.to_gain.0.bias"] = (width,)
        shapes[f"{ada}.to_bias.weight"] = (width, width)
    return {k: rng.normal(size=s).astype(np.float32) for k, s in shapes.items()}


def test_atom_block_shares_its_adaptive_norm_and_has_zero_query_bias():
    state = _diffusion_state()
    out = rf3.diffusion_block(state, "blk", "enc", cross=True)
    for leaf in ("single_cond_layer_norm/scale", "single_cond_scale/weights"):
        np.testing.assert_array_equal(out[f"encq{leaf}"], out[f"enck{leaf}"])
    assert "encsingle_cond_layer_norm/scale" not in out
    assert out["encq_projection/bias"].shape == (2, 4)
    assert not out["encq_projection/bias"].any()
    assert "pair_input_layer_norm/offset" not in out
    np.testing.assert_array_equal(
        out["encquery_layer_norm/offset"],
        state["blk.attention_pair_bias.query_layer_norm.bias"],
    )
    self_block = rf3.diffusion_block(state, "blk", "t", cross=False)
    assert "tsingle_cond_layer_norm/scale" in self_block
    assert "tqsingle_cond_layer_norm/scale" not in self_block


def test_flat_attention_names_skip_the_module():
    names = rf3.GRID.attention
    assert names("x.tri_attn_start", "to_q.weight") == "x.tri_attn_start.to_q.weight"
    assert b.AttentionNames()("x", "linear_q.weight") == "x.mha.linear_q.weight"
