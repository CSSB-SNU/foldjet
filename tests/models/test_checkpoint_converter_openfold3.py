"""The OpenFold3 / OpenBind 0 converter on synthetic tensors.

The real releases are checked record by record against their locked blobs by
``tools/checkpoints/compare_conversion.py openfold3|openbind0``.
"""

from __future__ import annotations

import numpy as np
import pytest

from foldjet.models.checkpoints import converters
from foldjet.models.checkpoints.converters import alphabets
from foldjet.models.checkpoints.converters import openfold3 as of3

#: Tensor-name suffix -> shape, where ``[8, 4]`` would not map: the template's
#: scalar features are one column, its restype ones 32 classes, the outer
#: product's output reads hidden².
_SHAPES = {
    "outer_product_mean.linear_out.weight": (8, 64),
    "aatype_linear_1.weight": (8, 32),
    "aatype_linear_2.weight": (8, 32),
    **{
        f"{leaf}.weight": (8, 1)
        for leaf in (
            "pseudo_beta_mask_linear",
            "x_linear",
            "y_linear",
            "z_linear",
            "backbone_mask_linear",
        )
    },
}


class _AnyState(dict):
    """A state dict that holds every tensor name: ``[8, 4]`` values, by name.

    ``missing`` names the tensors it does NOT hold (the release markers).
    """

    def __init__(self, missing: frozenset[str] = frozenset()) -> None:
        super().__init__()
        self.missing = missing

    def __contains__(self, name: object) -> bool:
        return name not in self.missing

    def __missing__(self, name: str) -> np.ndarray:
        if name in self.missing:
            raise KeyError(name)
        seed = sum(name.encode()) + len(name)
        shape = next(
            (s for suffix, s in _SHAPES.items() if name.endswith(suffix)), (8, 4)
        )
        value = np.random.default_rng(seed).standard_normal(shape)
        self[name] = value.astype(np.float32)
        return self[name]


def test_both_releases_are_registered_to_this_module():
    for model in ("openfold3", "openbind0"):
        assert converters.REGISTRY[model] == "openfold3"
        assert converters.converter(model) is of3.convert


def test_release_is_told_apart_by_the_shared_pair_norm():
    assert of3.release_model({of3.SHARED_PAIR_NORM: 0}) == "openbind0"
    assert of3.release_model({"layer_norm_z.weight": 0}) == "openfold3"


@pytest.mark.parametrize(
    ("model", "state"),
    [("openfold3", {of3.SHARED_PAIR_NORM: 0}), ("openbind0", {})],
)
def test_the_other_release_is_refused(model, state):
    with pytest.raises(ValueError, match="not " + model):
        of3.check(model, state, {})


def test_dimension_mismatch_is_refused():
    dims = {
        "n_pairformer": 47,
        "n_msa": 4,
        "n_template": 2,
        "n_confidence": 4,
        "n_diff_token": 24,
        "c_z": 128,
    }
    with pytest.raises(ValueError, match="n_pairformer is 47"):
        of3.check("openfold3", {}, dims)


def test_elements_pad_to_128_and_read_one_based():
    weight = np.arange(119 * 2, dtype=np.float32).reshape(119, 2)
    rows = of3.element_rows(weight)
    assert rows.shape == (128, 2)
    # FoldJet's element e (1-based) reads the release's row e - 1.
    np.testing.assert_array_equal(rows[1:120], weight)
    np.testing.assert_array_equal(rows[0], weight[0])
    assert not rows[120:].any()


def test_per_atom_logits_split_atoms_and_bins():
    atoms, bins, c_s = 23, 3, 5
    weight = np.arange(atoms * bins * c_s, dtype=np.float32).reshape(-1, c_s)
    out = of3._per_atom({"w": weight}, "w", bins)
    assert out.shape == (c_s, of3.CONFIDENCE_ATOMS, bins)
    for atom, bin_ in ((0, 0), (7, 2), (22, 1)):
        np.testing.assert_array_equal(out[:, atom, bin_], weight[atom * bins + bin_])
    assert not out[:, atoms:].any()


def test_template_restype_rows_cross_and_reorder():
    out = of3._template(_AnyState(), layers=1)
    single = f"{of3.EVOFORMER}/template_embedding/single_template_embedding"
    embedder = "template_embedder.template_pair_embedder"
    state = _AnyState()
    for index, leaf in ((2, "aatype_linear_2"), (3, "aatype_linear_1")):
        expected = state[f"{embedder}.{leaf}.weight"].T[alphabets.OPENFOLD_RESTYPE]
        got = out[f"{single}/template_pair_embedding_{index}/weights"]
        np.testing.assert_array_equal(got, expected)


def test_msa_block_without_msa_update_has_only_pair_records():
    row = "m.msa_att_row.layer_norm_m.weight"
    transition = "m.msa_transition.layer_norm.weight"
    full = of3._msa(_AnyState(), "m")
    last = of3._msa(_AnyState(frozenset({row, transition})), "m")
    assert any(key.startswith("msa_attention1/") for key in full)
    assert any(key.startswith("msa_transition/") for key in full)
    assert set(last) == {
        key
        for key in full
        if not key.startswith(("msa_attention1/", "msa_transition/"))
    }


def test_token_transformer_scopes_follow_the_pair_norm():
    count = 8
    preview = of3.token_transformer(_AnyState(frozenset({of3.SHARED_PAIR_NORM})), count)
    openbind = of3.token_transformer(_AnyState(), count)
    scope = f"{of3.DIFFUSION}/transformer"
    per_block = f"{scope}/__layer_stack_no_per_layer/__layer_stack_no_per_layer"
    assert all(key.startswith(per_block) for key in preview)
    assert preview[f"{per_block}/pair_input_layer_norm/scale"].shape[:2] == (2, 4)
    shared = f"{scope}/__layer_stack_with_per_layer"
    assert f"{scope}/pair_input_layer_norm/scale" in openbind
    bias = openbind[f"{shared}/pair_logits_projection/weights"]
    assert bias.shape == (2, 4, 4, 8)  # [groups, c_z, blocks per group, heads]
    state = _AnyState()
    block5 = state[
        f"{of3.TOKEN_TRANSFORMER}.blocks.5.attention_pair_bias.linear_z.weight"
    ]
    np.testing.assert_array_equal(bias[1, :, 1], block5.T)
    assert not any("pair_input_layer_norm" in key for key in openbind if "/__" in key)
