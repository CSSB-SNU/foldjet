"""The in-repo release converters: blob records, layout transforms, registry, CLI.

Each released model's conversion is checked against its locked blob by
``tools/checkpoints/compare_conversion.py`` (needs the releases); these tests
cover the framework on synthetic tensors.
"""

from __future__ import annotations

import importlib
import subprocess
import sys

import numpy as np
import pytest
import torch

from foldjet.models.checkpoints import convert as convert_cli
from foldjet.models.checkpoints import converters, download
from foldjet.models.checkpoints.converters import alphabets, records, tensors
from foldjet.models.checkpoints.converters import blocks as b
from foldjet.models.checkpoints.converters.protenix import NAMES as PROTENIX


def _random(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


# --- records ------------------------------------------------------------------


def test_blob_is_meta_then_sorted_records_at_float32(tmp_path):
    params = {
        "z/scope/weights": _random(3, 2).astype(np.float64),
        "a/scope/bias": _random(4),
        "a/scope/alpha": np.arange(5, dtype=np.int64),
    }
    path = records.write_blob(tmp_path / "toy.bin.zst", params)
    read = [(scope, name, tensor) for scope, name, tensor in records.iter_blob(path)]
    assert [(s, n) for s, n, _ in read] == [
        ("__meta__", "__identifier__"),
        ("__meta__", "__convention__"),
        ("a/scope", "alpha"),
        ("a/scope", "bias"),
        ("z/scope", "weights"),
    ]
    identifier = bytes(read[0][2].numpy()).rstrip(b"\0")
    assert identifier == b"toy"
    assert read[1][2].tolist() == [records.BLOB_CONVENTION]
    for scope, name, tensor in read[2:]:
        assert tensor.dtype == torch.float32
        expected = np.asarray(params[f"{scope}/{name}"], dtype=np.float32)
        np.testing.assert_array_equal(tensor.numpy(), expected)


def test_blob_bytes_depend_on_parameters_only(tmp_path):
    params = {f"s{i}/w": _random(8, 8, seed=i) for i in range(4)}
    first = records.write_blob(tmp_path / "a" / "m.bin.zst", params)
    second = records.write_blob(
        tmp_path / "b" / "m.bin.zst", dict(reversed(list(params.items())))
    )
    assert first.read_bytes() == second.read_bytes()


def test_zero_sided_sibling_is_refused(tmp_path):
    live = _random(2, 2)
    with pytest.raises(ValueError, match="sibling"):
        records.write_blob(
            tmp_path / "m.bin.zst", {"x/w": live, "x_1/w": np.zeros_like(live)}
        )
    records.check_live_siblings({"x/w": live, "x_1/w": live})


def test_key_needs_scope_and_name():
    assert records.split_key("a/b/c") == ("a/b", "c")
    with pytest.raises(ValueError, match="scope"):
        records.split_key("bare")


# --- tensors ------------------------------------------------------------------


def test_linear_and_head_layouts():
    w = _random(6, 4)  # [heads 2 * dim 3, in 4]
    np.testing.assert_array_equal(tensors.linear(w), w.T)
    last = tensors.heads_last(w, 2)
    first = tensors.heads_first(w, 2)
    assert last.shape == (4, 2, 3)
    assert first.shape == (2, 3, 4)
    for h in range(2):
        for d in range(3):
            np.testing.assert_array_equal(last[:, h, d], w[h * 3 + d])
            np.testing.assert_array_equal(first[h, d], w[h * 3 + d])


def test_glu_layouts():
    a, c = _random(3, 2, seed=1), _random(3, 2, seed=2)
    inter = tensors.glu_interleaved(a, c)
    np.testing.assert_array_equal(inter[:, 0::2], a.T)
    np.testing.assert_array_equal(inter[:, 1::2], c.T)
    block = tensors.glu_concatenated(a, c)
    np.testing.assert_array_equal(block, np.concatenate([a.T, c.T], axis=1))


def test_element_shift_reads_one_based_index():
    w = _random(5, 3)
    shifted = tensors.shift_element_rows(w)
    for element in range(5):
        np.testing.assert_array_equal(shifted[element], w[max(0, element - 1)])


def test_per_atom_logits_pad():
    w = _random(3, 4, 2)  # [atoms, c, bins]
    out = tensors.per_atom_logits(w, 5)
    assert out.shape == (4, 5, 2)
    np.testing.assert_array_equal(out[:, :3], w.transpose(1, 0, 2))
    assert not out[:, 3:].any()


def test_stack_zero_fills_and_groups():
    blocks = [{"a": _random(2), "b": _random(3)}, {"a": _random(2, seed=1)}]
    stacked = tensors.stack(blocks)
    assert stacked["b"].shape == (2, 3)
    assert not stacked["b"][1].any()
    grouped = tensors.stack_grouped([{"w": np.full(2, i)} for i in range(6)], 2)
    assert grouped["w"].shape == (2, 3, 2)
    assert grouped["w"][1, 0, 0] == 3


def test_count_blocks_and_strip_prefix():
    state = {"module.x.blocks.0.w": 1, "module.x.blocks.2.w": 1, "y": 1}
    stripped = tensors.strip_prefix(state)
    assert set(stripped) == {"x.blocks.0.w", "x.blocks.2.w", "y"}
    assert tensors.count_blocks(stripped, "x.blocks") == 3
    assert tensors.count_blocks(stripped, "z.blocks") == 0


# --- alphabets ----------------------------------------------------------------


def test_openfold_alphabet_is_a_permutation_without_unknown_dna():
    assert sorted({*alphabets.OPENFOLD_RESTYPE.tolist()}) == [
        i for i in range(32) if i != alphabets.OPENFOLD_UNKNOWN_DNA
    ]
    assert alphabets.OPENFOLD_RESTYPE[21] == 31  # FoldJet gap <- OpenFold gap
    assert sorted(alphabets.OPENFOLD_MSA.tolist()) == list(range(32))


def test_target_feat_rows_order():
    w = np.arange(449, dtype=np.float32)[:, None]
    out = alphabets.target_feat_rows(w)[:, 0]
    assert out.shape == (447,)
    assert out[0] == 384  # restype ALA
    assert out[21] == 384 + 31  # gap
    assert out[31] == 416  # profile ALA
    assert out[62] == 448  # deletion mean
    np.testing.assert_array_equal(out[63:], np.arange(384))


def test_single_condition_rows_keep_unknown_dna():
    values = np.arange(10 + 449, dtype=np.float32)
    out = alphabets.single_condition_rows(values, 10)
    assert out.shape == (10 + 449,)
    np.testing.assert_array_equal(out[:10], np.arange(10))
    assert out[10 + 31] == 10 + 384 + 30  # restype unknown DNA after 31 classes
    assert out[10 + 63] == 10 + 416 + 30  # profile unknown DNA


# --- blocks -------------------------------------------------------------------


def _triangle_state(prefix: str, c: int = 4) -> dict[str, np.ndarray]:
    state = {}
    for i, leaf in enumerate(("linear_a_p", "linear_b_p", "linear_a_g", "linear_b_g")):
        state[f"{prefix}.{leaf}.weight"] = _random(c, c, seed=i)
    for leaf in ("linear_g", "linear_z"):
        state[f"{prefix}.{leaf}.weight"] = _random(c, c, seed=9)
    for leaf in ("layer_norm_in", "layer_norm_out"):
        state[f"{prefix}.{leaf}.weight"] = _random(c)
        state[f"{prefix}.{leaf}.bias"] = _random(c)
    return state


def test_incoming_triangle_swaps_halves():
    state = _triangle_state("t")
    out_ = b.triangle_multiplication(state, "t", PROTENIX.triangle, outgoing=True)
    in_ = b.triangle_multiplication(state, "t", PROTENIX.triangle, outgoing=False)
    np.testing.assert_array_equal(
        out_["projection/weights"][:, 0::2], state["t.linear_a_p.weight"].T
    )
    np.testing.assert_array_equal(
        in_["projection/weights"][:, 0::2], state["t.linear_b_p.weight"].T
    )
    assert set(out_) == {
        "left_norm_input/scale",
        "left_norm_input/offset",
        "center_norm/scale",
        "center_norm/offset",
        "gating_linear/weights",
        "output_projection/weights",
        "projection/weights",
        "gate/weights",
    }


def test_outer_product_output_reshape():
    state = {
        "o.layer_norm.weight": _random(5),
        "o.layer_norm.bias": _random(5),
        "o.linear_1.weight": _random(2, 5),
        "o.linear_2.weight": _random(2, 5),
        "o.linear_out.weight": _random(3, 4),
        "o.linear_out.bias": _random(3),
    }
    out = b.outer_product_mean(state, "o", PROTENIX.outer_product)
    assert out["output_w"].shape == (2, 2, 3)
    np.testing.assert_array_equal(
        out["output_w"].reshape(4, 3), state["o.linear_out.weight"].T
    )


def test_missing_tensor_is_named():
    with pytest.raises(KeyError, match=r"t\.layer_norm_in\.weight"):
        b.triangle_multiplication({}, "t", PROTENIX.triangle, outgoing=True)


# --- registry and command line ------------------------------------------------


@pytest.mark.parametrize("model", sorted(converters.REGISTRY))
def test_every_registered_model_has_a_converter(model):
    module = importlib.import_module(
        f"{converters.__name__}.{converters.REGISTRY[model]}"
    )
    assert model in module.MODELS
    assert callable(converters.converter(model))
    assert model in convert_cli.MODELS


def test_unregistered_model_has_no_converter():
    with pytest.raises(KeyError, match="no-such-model"):
        converters.converter("no-such-model")


def test_registry_import_loads_no_numpy_or_torch():
    code = (
        "import sys, foldjet.models.checkpoints; before = set(sys.modules); "
        "import foldjet.models.checkpoints.converters as c; assert c.REGISTRY; "
        "print(' '.join(sorted(set(sys.modules) - before)))"
    )
    result = subprocess.run(  # noqa: S603 - this interpreter, fixed code
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    added = result.stdout.split()
    assert not [m for m in added if m.split(".")[0] in {"numpy", "torch"}]


@pytest.mark.parametrize("model", sorted(converters.REGISTRY))
def test_cli_converts_every_model_in_repo(model, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(convert_cli, "_conversion_profile", lambda: None)
    monkeypatch.setattr(
        converters,
        "convert",
        lambda name, checkpoint, output: calls.append(name) or output / "x",
    )
    argv = ["--model", model, "--checkpoint", "raw.pt", "--out", str(tmp_path)]
    assert convert_cli.main(argv) == 0
    assert calls == [model]


def test_cli_takes_no_external_key_maps(tmp_path):
    with pytest.raises(SystemExit):
        convert_cli.main(
            [
                "--model",
                "protenix1",
                "--checkpoint",
                "raw.pt",
                "--reference",
                "elsewhere",
                "--out",
                str(tmp_path),
            ]
        )


def test_every_catalog_converter_is_in_repo():
    names = {
        spec["converter"]
        for spec in download.catalog()["models"].values()
        if spec.get("converter")
    }
    assert names
    assert names <= set(converters.REGISTRY)
    assert set(convert_cli.MODELS) == set(converters.REGISTRY)


@pytest.mark.parametrize(
    "model",
    sorted(n for n, s in download.catalog()["models"].items() if s.get("converter")),
)
def test_download_conversion_fetches_no_external_repository(
    model, tmp_path, monkeypatch
):
    commands = []
    monkeypatch.setattr(
        download.subprocess, "run", lambda command, **_: commands.append(command)
    )
    download._convert(model, tmp_path / "raw", tmp_path)
    assert len(commands) == 1
    (command,) = commands
    assert command[:3] == [sys.executable, "-m", "foldjet.models.checkpoints.convert"]
    assert "--reference" not in command
    assert not hasattr(download, "_reference")


# --- OpenDDE-v2 ----------------------------------------------------------------


def test_opendde_v2_distance_bins_accept_the_release_rounding_only():
    """The release's frozen bin buffers: fp32 arange drift (v1) and bf16 (v2) pass."""
    from foldjet.models.checkpoints.converters import opendde

    lower = np.arange(39, dtype=np.float64) * 1.25 + 3.25
    upper = np.concatenate([lower[1:], [1e6]])
    v1_lower = lower.astype(np.float32)
    v1_lower[2] = 5.7500152587890625  # as stored in opendde.pt
    v2_upper = torch.tensor(upper).bfloat16().float().numpy()  # 1e6 -> 999424
    state = {
        "confidence_head.lower_bins": v1_lower,
        "confidence_head.upper_bins": v2_upper,
    }
    opendde._check_distance_bins(state, "confidence_head")
    state["confidence_head.lower_bins"] = (lower + 0.01).astype(np.float32)
    with pytest.raises(ValueError, match="distance bins"):
        opendde._check_distance_bins(state, "confidence_head")


def test_opendde_v2_refuses_a_release_tensor_it_does_not_map(tmp_path, monkeypatch):
    """Exact conversion: a release tensor no record reads is an error, not a drop."""
    from foldjet.models.checkpoints.converters import opendde

    state = {"read.weight": np.ones(2), "stray.weight": np.ones(2)}
    monkeypatch.setattr(opendde, "load", lambda _: state)
    monkeypatch.setattr(opendde, "check", lambda *_: None)
    monkeypatch.setattr(
        opendde, "parameters", lambda s: {"x/weights": tensors.get(s, "read.weight")}
    )
    with pytest.raises(ValueError, match=r"1 release tensors map to no record: stray"):
        opendde.convert("opendde_v2", tmp_path / "in.pt", tmp_path)


def test_opendde_v2_is_the_512_channel_opendde():
    from foldjet.models.checkpoints.converters import opendde
    from foldjet.modules.dense.spec import EXACT_CONVENTIONS, SPECS

    v1, v2 = SPECS["opendde"], SPECS["opendde-v2"]
    assert opendde.FAMILIES == {"opendde": "opendde", "opendde_v2": "opendde-v2"}
    assert (v2.seq_channel, v2.pair_channel, v2.pair_heads) == (512, 512, 16)
    assert (v2.diffusion_pair_channel, v2.diffusion_seq_channel) == (256, 512)
    assert (v1.distance_constraint_channels, v2.distance_constraint_channels) == (0, 5)
    # OpenDDE 2.0.0 pads an absent template as four gap templates (1.x: one).
    assert (v1.empty_template_gap, v2.empty_template_gap) == ("first", "all")
    assert EXACT_CONVENTIONS["opendde-v2"] == EXACT_CONVENTIONS["opendde"]
    same = {
        f
        for f in v1.__dataclass_fields__
        if f
        not in {
            "family",
            "seq_channel",
            "pair_channel",
            "pair_heads",
            "diffusion_pair_channel",
            "diffusion_seq_channel",
            "distance_constraint_channels",
            "empty_template_gap",
        }
    }
    assert {f: getattr(v2, f) for f in same} == {f: getattr(v1, f) for f in same}
