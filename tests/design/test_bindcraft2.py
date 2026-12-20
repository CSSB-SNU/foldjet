"""BindCraft2: the spec row, the settings layering, and the pieces that differ from v1.

Nothing here folds anything; the AF2 network is not needed.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from foldjet.design.hallucination import bindcraft2 as bc2
from foldjet.design.hallucination import losses as bl
from foldjet.design.hallucination import loop as hl
from foldjet.design.hallucination.spec import BINDCRAFT, BINDCRAFT2, SPECS


def test_row_registered_and_v1_untouched():
    assert SPECS["bindcraft2"] is BINDCRAFT2
    assert BINDCRAFT.stage_checks != BINDCRAFT2.stage_checks
    assert BINDCRAFT.pae_columns != "binder"
    assert BINDCRAFT.linear_omit_zero is False
    assert BINDCRAFT.profile_hard is False


def test_row_values():
    s = BINDCRAFT2
    assert s.pae_columns == "binder" and s.i_pae_columns == "target"
    assert s.mutation_weighting == "interface_iptm"
    assert s.stage_checks["final"] == (0.7, 0.7)
    assert [st.name for st in s.stages] == ["screen", "refine", "anneal", "harden", "mutate"]
    assert [st.iters for st in s.stages] == [50, 25, 45, 5, 15]
    assert s.stages[3].resume_best and s.stages[3].clear_best


def test_settings_layering_and_schedule():
    settings = bc2.load_settings({"screen_steps": 10, "mutate_steps": 0})
    stages = bc2.schedule_from_settings(settings)
    assert [s.name for s in stages] == ["screen", "refine", "anneal", "harden"]
    assert stages[0].iters == 10


def test_soft_sequence_linear_omit_zero():
    params = torch.randn(6, 20)
    bias = torch.zeros(6, 20)
    bias[:, 1] = -1e7
    out = hl.soft_sequence(params, bias, temp=1.0, soft=0.0, linear_omit=True)
    assert torch.all(out["pseudo"][:, 1] == 0)


def test_per_residue_iptm_range_and_masking():
    torch.manual_seed(0)
    logits = torch.randn(12, 12, 64)
    asym = torch.arange(12) >= 7
    per = bc2.per_residue_iptm(logits, asym)
    assert per.shape == (12,)
    assert bool(((per >= 0) & (per <= 1)).all())
    one_chain = bc2.per_residue_iptm(logits, torch.zeros(12, dtype=torch.long))
    assert torch.all(one_chain == 0)


def test_interface_weights_normalised():
    torch.manual_seed(1)
    n, t = 20, 12
    pos = torch.zeros(n, 37, 3)
    pos[:, 1] = torch.randn(n, 3) * 3
    pos[:, 3] = pos[:, 1] + 0.5
    out = SimpleNamespace(
        positions=pos,
        atom_mask=torch.ones(n, 37),
        aligned_error_logits=torch.randn(n, n, 64),
    )
    w = bc2.interface_weights(out, t, n - t)
    assert w.shape == (n - t,)
    assert (w >= 0).all() and math.isfinite(float(w.sum()))


def test_padded_length():
    from foldjet.design.af2.features import padded_length

    assert padded_length(215, 64) == 256
    assert padded_length(192, 64) == 192
    assert padded_length(215, 0) == 215
    assert padded_length(215, 1) == 215


def test_pad_features_masks_the_padding_and_keeps_the_real_rows():
    from foldjet.design.af2.features import binder_features, pad_features

    target = 6
    feats = binder_features(
        target_aatype=torch.arange(target) % 20,
        target_all_atom_positions=torch.randn(target, 37, 3),
        target_all_atom_mask=torch.ones(target, 37),
        binder_length=5,
    )
    total = target + 5
    padded = pad_features(feats, 16)
    for key, value in padded.items():
        assert 16 in value.shape, key
    assert padded["seq_mask"].tolist() == [1.0] * total + [0.0] * 5
    assert padded["msa_mask"][0, total:].sum() == 0
    assert padded["template_all_atom_mask"][:, total:].sum() == 0
    assert padded["asym_id"][total:].tolist() == [feats["asym_id"][-1].item()] * 5
    assert padded["residue_index"][total:].tolist() == [feats["residue_index"][-1].item() + k for k in range(1, 6)]
    assert padded["atom37_atom_exists"][total:].sum() == 0
    for key, value in feats.items():
        axis = 1 if value.ndim > 1 and value.shape[1] == total and value.shape[0] != total else 0
        assert torch.equal(padded[key].narrow(axis, 0, total), value), key
    assert pad_features(feats, total)["seq_mask"].shape == feats["seq_mask"].shape
