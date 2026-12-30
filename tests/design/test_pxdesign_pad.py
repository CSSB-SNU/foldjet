"""The 64-token buckets of PXDesign-d training (CPU)."""

from __future__ import annotations

import pytest
import torch

from foldjet.models.design import pxdesign_pad as pp


def _example(n: int, a: int) -> tuple[dict, dict]:
    token_of = torch.arange(a) * n // a
    rep = torch.zeros(a, dtype=torch.int64)
    rep[[int((token_of == t).nonzero()[0]) for t in range(n)]] = 1
    feats = {
        "token_index": torch.arange(n),
        "restype": torch.rand(n, 36),
        "token_bonds": torch.rand(n, n),
        "conditional_templ": torch.zeros(n, n, dtype=torch.int64),
        "msa": torch.zeros(1, n, dtype=torch.int64),
        "template_all_atom_positions": torch.rand(4, n, 37, 3),
        "ref_pos": torch.rand(a, 3),
        "ref_mask": torch.ones(a, dtype=torch.int64),
        "ref_space_uid": token_of.clone(),
        "atom_to_token_idx": token_of.clone(),
        "bond_mask": torch.zeros(a, a, dtype=torch.int64),
        "distogram_rep_atom_mask": rep,
        "resolution": torch.ones(1),
    }
    label = {"coordinate": torch.rand(a, 3), "coordinate_mask": torch.ones(a)}
    return feats, label


def test_bucket_has_a_padding_token_and_is_a_multiple_of_64() -> None:
    assert pp.token_bucket(63) == 64
    assert pp.token_bucket(64) == 128  # a full bucket still needs one padding token
    assert pp.token_bucket(135) == 192
    assert all(
        pp.token_bucket(n) % 64 == 0 and pp.token_bucket(n) > n for n in range(1, 700)
    )


def test_padded_shapes_and_masks() -> None:
    n, a = 135, 859
    feats, label = pp.pad_example(*_example(n, a))
    tokens, atoms = pp.token_bucket(n), pp.atom_capacity(pp.token_bucket(n))
    assert feats["restype"].shape == (tokens, 36)
    assert feats["token_bonds"].shape == (tokens, tokens)
    assert feats["msa"].shape == (1, tokens)
    assert feats["template_all_atom_positions"].shape == (4, tokens, 37, 3)
    assert feats["ref_pos"].shape == (atoms, 3)
    assert feats["bond_mask"].shape == (atoms, atoms)
    assert label["coordinate"].shape == (atoms, 3)
    assert feats["resolution"].shape == (1,)
    assert int(feats["token_valid"].sum()) == n
    assert int(feats["atom_valid"].sum()) == a
    assert feats["token_valid"][:n].all()
    assert feats["atom_valid"][:a].all()
    assert not label["coordinate_mask"][a:].any()
    assert not feats["ref_mask"][a:].any()


def test_padding_atoms_belong_to_the_last_padding_token() -> None:
    n, a = 100, 700
    feats, _ = pp.pad_example(*_example(n, a))
    tokens = pp.token_bucket(n)
    assert (feats["atom_to_token_idx"][a:] == tokens - 1).all()
    assert tokens - 1 >= n  # a padding token
    assert (
        int(feats["atom_to_token_idx"].max()) + 1 == tokens
    )  # the aggregation over atoms yields the bucket's length
    assert (feats["atom_to_token_idx"][:a] < n).all()
    assert not (
        feats["ref_space_uid"][a:] == feats["ref_space_uid"][:a, None]
    ).any()  # a conformer of their own


def test_real_values_are_unchanged() -> None:
    feats, label = _example(70, 400)
    padded, padded_label = pp.pad_example(feats, label)
    assert torch.equal(padded["restype"][:70], feats["restype"])
    assert torch.equal(padded["token_bonds"][:70, :70], feats["token_bonds"])
    assert torch.equal(padded["ref_pos"][:400], feats["ref_pos"])
    assert torch.equal(padded_label["coordinate"][:400], label["coordinate"])


def test_representative_index_has_one_entry_per_bucket_token() -> None:
    n, a = 90, 500
    feats, _ = pp.pad_example(*_example(n, a))
    index = feats["distogram_rep_index"]
    assert index.numel() == pp.token_bucket(n)
    assert (index[:n] < a).all()
    assert (
        index[n:] == pp.atom_capacity(pp.token_bucket(n)) - 1
    ).all()  # a padding atom: coordinate_mask 0


def test_an_example_over_the_atom_capacity_is_refused() -> None:
    n = 100
    feats, label = _example(
        n, pp.atom_capacity(pp.token_bucket(n))
    )  # no padding atom left
    assert pp.pad_example(feats, label) is None


@pytest.mark.parametrize("n", [1, 63, 64, 640])
def test_bucket_grid_is_small(n: int) -> None:
    assert pp.token_bucket(n) in range(64, 705, 64)
