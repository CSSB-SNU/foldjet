"""The ESMFold2 converter: release guards and its family-specific layouts.

The conversion of each release is checked against its locked blob and
``.lm.npz`` by ``tools/checkpoints/compare_conversion.py``; these tests cover
the guards and layouts on synthetic tensors.
"""

import json

import numpy as np
import pytest

from foldjet.models.checkpoints import converters
from foldjet.models.checkpoints.converters import esmfold2
from foldjet.models.modules.dense.spec import SPECS


def _random(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


@pytest.fixture(params=["esmfold2", "esmfold2_fast"])
def release(request):
    model = request.param
    spec = SPECS[model.replace("_fast", "-fast")]
    dimensions = {
        "c_z": spec.pair_channel,
        "n_trunk": spec.trunk_layers,
        "n_msa": spec.msa_layers,
        "n_coda": spec.coda_layers,
        "n_lm_encoder": spec.lm_encoder_layers,
        "n_diff_token": spec.diffusion_blocks,
        "msa_head_width": 16 if spec.msa_layers else 0,
        "num_bins": spec.distogram_bins,
        "conf_bins": 39,
    }
    return model, dimensions


def test_both_models_are_registered():
    for model in esmfold2.MODELS:
        assert converters.REGISTRY[model] == "esmfold2"
        assert converters.converter(model) is esmfold2.convert


def test_matching_release_dimensions_are_accepted(release):
    model, dimensions = release
    esmfold2.check(model, dimensions)


@pytest.mark.parametrize(
    "field",
    [
        "c_z",
        "n_trunk",
        "n_msa",
        "n_coda",
        "n_lm_encoder",
        "n_diff_token",
        "msa_head_width",
        "num_bins",
        "conf_bins",
    ],
)
def test_wrong_release_dimensions_are_rejected(release, field):
    model, dimensions = release
    dimensions[field] += 1
    with pytest.raises(ValueError, match=field):
        esmfold2.check(model, dimensions)


def test_release_without_confidence_head_skips_its_bins(release):
    model, dimensions = release
    del dimensions["conf_bins"]
    esmfold2.check(model, dimensions)


_PROFILE = {
    "inference_num_steps": 14,
    "gamma_0": 0.8,
    "gamma_min": 1.0,
    "noise_scale": 1.003,
    "step_scale": 1.5,
    "inference_s_min": 0.0004,
    "inference_s_max": 160.0,
    "inference_p": 7.0,
}


@pytest.mark.parametrize("field", [*_PROFILE, "max_inference_sigma"])
def test_sampler_mismatch_is_rejected(release, field, tmp_path):
    model, _ = release
    (tmp_path / "config.json").write_text(json.dumps({"structure_head": {field: 999}}))
    with pytest.raises(ValueError, match=field):
        esmfold2.check_config(model, tmp_path)


def test_original_sampler_profile_is_accepted(release, tmp_path):
    model, _ = release
    (tmp_path / "config.json").write_text(json.dumps({"structure_head": _PROFILE}))
    assert esmfold2.check_config(model, tmp_path)["structure_head"] == _PROFILE
    assert esmfold2.check_config(model, tmp_path / "model.safetensors") is None


def test_alphabet_is_a_permutation_with_the_gap_at_class_one():
    classes = esmfold2.ESM_RESTYPE.tolist()
    assert sorted(classes) == list(range(1, 33))
    assert classes[:20] == list(range(2, 22))  # residues
    assert classes[20] == 22  # UNK
    assert classes[21] == 1  # gap
    assert classes[22:] == list(range(23, 33))  # nucleic, one slot up


def test_s_input_rows_reorder_and_drop():
    w = np.arange(451, dtype=np.float32)[:, None]
    rows = esmfold2.s_input_rows(w)[:, 0]
    assert rows.shape == (447,)
    assert rows[0] == 384 + 2  # restype ALA
    assert rows[21] == 384 + 1  # restype gap
    assert rows[31] == 417 + 2  # profile ALA
    assert rows[62] == 450  # deletion mean
    np.testing.assert_array_equal(rows[63:], np.arange(384))
    order = esmfold2.s_input_order(w)[:, 0]
    np.testing.assert_array_equal(
        order, np.concatenate([np.arange(384, 451), np.arange(384)])
    )


def test_msa_rows_keep_every_class():
    w = np.arange(35, dtype=np.float32)[:, None]
    rows = esmfold2.msa_rows(w)[:, 0]
    np.testing.assert_array_equal(rows[:32], esmfold2.ESM_RESTYPE)
    np.testing.assert_array_equal(rows[32:], [33, 34])


def _triangle_state(prefix: str, c: int = 4, hidden: int = 3) -> dict:
    state = {f"{prefix}._engine.proj_bundle.weight": _random(4 * hidden, c)}
    for leaf, shape in (("proj_gate", (c, c)), ("proj_emit", (c, hidden))):
        state[f"{prefix}._engine.{leaf}.weight"] = _random(*shape, seed=1)
    for leaf in ("norm_start", "norm_mix"):
        state[f"{prefix}._engine.{leaf}.weight"] = _random(c)
        state[f"{prefix}._engine.{leaf}.bias"] = _random(c)
    return state


@pytest.mark.parametrize("outgoing", [True, False])
def test_bundled_triangle_splits_signal_then_gate(outgoing):
    state = _triangle_state("t")
    out = esmfold2.triangle(state, "t", outgoing=outgoing)
    left, right, left_gate, right_gate = np.split(
        state["t._engine.proj_bundle.weight"], 4
    )
    if not outgoing:
        left, right, left_gate, right_gate = right, left, right_gate, left_gate
    np.testing.assert_array_equal(out["projection/weights"][:, 0::2], left.T)
    np.testing.assert_array_equal(out["projection/weights"][:, 1::2], right.T)
    np.testing.assert_array_equal(out["gate/weights"][:, 0::2], left_gate.T)
    np.testing.assert_array_equal(out["gate/weights"][:, 1::2], right_gate.T)
    assert "t._engine.proj_bundle.left.weight" not in state  # no write-through


def test_recycle_dynamics_fold():
    c = 3
    state = {
        "parcae_log_delta": _random(c, seed=1),
        "parcae_log_a": _random(c, seed=2),
        "parcae_b_cont": _random(c, c, seed=3),
    }
    decay, b_map = esmfold2.recycle_dynamics(state)
    delta = np.log1p(np.exp(state["parcae_log_delta"].astype(np.float64)))
    np.testing.assert_allclose(
        decay, np.exp(-delta * np.exp(state["parcae_log_a"])), rtol=1e-6
    )
    x = _random(2, c, seed=4)
    # The forward is F.linear(x, b) = x @ b.T; the record is applied as x @ W.
    np.testing.assert_allclose(
        x @ b_map, x @ (delta[:, None] * state["parcae_b_cont"]).T, rtol=1e-5
    )
    assert decay.dtype == b_map.dtype == np.float32


def test_language_model_shim_entries():
    lm, mlp = "language_model", "language_model.base_z_mlp"
    state = {
        f"{lm}.base_z_combine": _random(5),
        f"{lm}.base_z_linear.0.weight": _random(8),
        f"{lm}.base_z_linear.0.bias": _random(8),
        f"{lm}.base_z_linear.1.weight": _random(6, 8),
        f"{mlp}.0.downproject.weight": _random(4, 6),
        f"{mlp}.0.downproject.bias": _random(4),
        f"{mlp}.0.output_mlp.0.weight": _random(7, 8),
        f"{mlp}.0.output_mlp.0.bias": _random(7),
        f"{mlp}.0.output_mlp.2.weight": _random(6, 7),
        f"{mlp}.0.output_mlp.2.bias": _random(6),
        f"{mlp}.1.weight": _random(6),
        f"{mlp}.1.bias": _random(6),
    }
    out = esmfold2.language_model(state)
    assert list(out) == [
        "combine",
        "lm_norm.scale",
        "lm_norm.offset",
        "lm_projection.weights",
        "downproject.weights",
        "downproject.bias",
        "pair_mlp_1.weights",
        "pair_mlp_1.bias",
        "pair_mlp_2.weights",
        "pair_mlp_2.bias",
        "pair_norm.scale",
        "pair_norm.offset",
    ]
    assert out["combine"].sum() == pytest.approx(1.0, abs=1e-6)
    assert out["combine"].argmax() == state[f"{lm}.base_z_combine"].argmax()
    np.testing.assert_array_equal(
        out["lm_projection.weights"], state[f"{lm}.base_z_linear.1.weight"].T
    )


def test_atom_block_splits_the_fused_modulation():
    c = 8
    prefix = "a"
    state = {
        f"{prefix}.adaln_modulation.1.weight": _random(6 * c, c),
        f"{prefix}.attn.Wqkv.weight": _random(3 * c, c, seed=1),
        f"{prefix}.attn.gate_proj.weight": _random(c, c, seed=2),
        f"{prefix}.attn.out_proj.weight": _random(c, c, seed=3),
        f"{prefix}.ffn.w_up.weight": _random(2 * c, c, seed=4),
        f"{prefix}.ffn.w_down.weight": _random(c, 2 * c, seed=5),
    }
    out = esmfold2.atom_block(state, prefix, "x_")
    mod = state[f"{prefix}.adaln_modulation.1.weight"]
    np.testing.assert_array_equal(out["x_qsingle_cond_bias/weights"], mod[:c].T)
    np.testing.assert_array_equal(out["x_ksingle_cond_scale/weights"], mod[c : 2 * c].T)
    np.testing.assert_array_equal(
        out["x_ffw_adaptive_zero_cond/weights"], mod[5 * c :].T
    )
    heads = esmfold2.ATOM_HEADS
    assert out["x_v_projection/weights"].shape == (c, heads, c // heads)
    np.testing.assert_array_equal(
        out["x_k_projection/weights"].reshape(c, c),
        state[f"{prefix}.attn.Wqkv.weight"][c : 2 * c].T,
    )
    assert not out["x_q_projection/bias"].any()
