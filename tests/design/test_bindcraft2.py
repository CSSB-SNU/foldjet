"""BindCraft2: the spec row, the settings layering, and the pieces that differ from v1.

Nothing here folds anything; the AF2 network is not needed.
"""

from __future__ import annotations

import importlib.util
import math
from types import SimpleNamespace

import pytest
import torch

from foldjet.models.design.hallucination import bindcraft2 as bc2
from foldjet.models.design.hallucination import loop as hl
from foldjet.models.design.hallucination.spec import BINDCRAFT, BINDCRAFT2, SPECS

#: ``foldjet.models.design.models.af2`` imports openfold's config, which imports ``ml_collections``:
#: a dependency of the AlphaFold environment, not of FoldJet. The tests below that
#: reach into the AF2 package skip where it is absent, rather than failing the file.
needs_af2 = pytest.mark.skipif(
    importlib.util.find_spec("ml_collections") is None,
    reason="foldjet.models.design.models.af2 needs ml_collections (the AlphaFold environment)",
)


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
    assert [st.name for st in s.stages] == [
        "screen",
        "refine",
        "anneal",
        "harden",
        "mutate",
    ]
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


@needs_af2
def test_per_residue_iptm_range_and_masking():
    torch.manual_seed(0)
    logits = torch.randn(12, 12, 64)
    asym = torch.arange(12) >= 7
    per = bc2.per_residue_iptm(logits, asym)
    assert per.shape == (12,)
    assert bool(((per >= 0) & (per <= 1)).all())
    one_chain = bc2.per_residue_iptm(logits, torch.zeros(12, dtype=torch.long))
    assert torch.all(one_chain == 0)


@needs_af2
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


@needs_af2
def test_padded_length():
    from foldjet.models.design.models.af2.features import padded_length

    assert padded_length(215, 64) == 256
    assert padded_length(192, 64) == 192
    assert padded_length(215, 0) == 215
    assert padded_length(215, 1) == 215


def test_activation_checkpointing_is_decided_on_the_padded_length():
    """A length bucket runs (and allocates) at the padded length, so the threshold sees it."""
    from foldjet.models.design.hallucination.targets import checkpoint_blocks

    assert checkpoint_blocks(175) is None  # binder 60, unpadded
    assert checkpoint_blocks(192) is None  # binder 60, bucket 64
    assert checkpoint_blocks(215) is None  # binder 100, unpadded
    assert (
        checkpoint_blocks(256) == 1
    )  # binder 100, bucket 64: 38 GiB of pools without it
    assert checkpoint_blocks(320) == 1


@needs_af2
def test_pad_features_masks_the_padding_and_keeps_the_real_rows():
    from foldjet.models.design.models.af2.features import binder_features, pad_features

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
    assert padded["residue_index"][total:].tolist() == [
        feats["residue_index"][-1].item() + k for k in range(1, 6)
    ]
    assert padded["atom37_atom_exists"][total:].sum() == 0
    for key, value in feats.items():
        axis = (
            1
            if value.ndim > 1 and value.shape[1] == total and value.shape[0] != total
            else 0
        )
        assert torch.equal(padded[key].narrow(axis, 0, total), value), key
    assert pad_features(feats, total)["seq_mask"].shape == feats["seq_mask"].shape


# ---- the validation stage ------------------------------------------------------------
def _haiku_arrays():
    import numpy as np

    rng = np.random.RandomState(0)
    base = "protein_mpnn/~/"
    arrays = {"num_edges": np.asarray(48)}

    def lin(key, n_in, n_out, bias=True):
        arrays[f"{key}|w"] = rng.randn(n_in, n_out).astype(np.float32)
        if bias:
            arrays[f"{key}|b"] = rng.randn(n_out).astype(np.float32)

    def norm(key):
        arrays[f"{key}|scale"] = rng.randn(128).astype(np.float32)
        arrays[f"{key}|offset"] = rng.randn(128).astype(np.float32)

    lin(f"{base}protein_features/~/positional_encodings/~/embedding_linear", 66, 16)
    lin(f"{base}protein_features/~/edge_embedding", 416, 128, bias=False)
    norm(f"{base}protein_features/~/norm_edges")
    lin(f"{base}W_e", 128, 128)
    arrays[f"{base}embed_token|W_s"] = rng.randn(21, 128).astype(np.float32)
    lin(f"{base}W_out", 128, 21)
    for prefix, count, wide in (("enc", 3, True), ("dec", 3, False)):
        for i in range(count):
            scope = f"{base}{prefix}_layer" + (f"_{i}" if i else "")
            for n in ("norm1", "norm2") + (("norm3",) if wide else ()):
                norm(f"{scope}/~/{prefix}{i}_{n}")
            lin(f"{scope}/~/{prefix}{i}_W1", 384 if wide else 512, 128)
            lin(f"{scope}/~/{prefix}{i}_W2", 128, 128)
            lin(f"{scope}/~/{prefix}{i}_W3", 128, 128)
            if wide:
                lin(f"{scope}/~/{prefix}{i}_W11", 384, 128)
                lin(f"{scope}/~/{prefix}{i}_W12", 128, 128)
                lin(f"{scope}/~/{prefix}{i}_W13", 128, 128)
            ffn = f"{scope}/~/position_wise_feed_forward/~/{prefix}{i}_dense"
            lin(f"{ffn}_W_in", 128, 512)
            lin(f"{ffn}_W_out", 512, 128)
    return arrays


def test_haiku_mpnn_weights_load_strictly_into_the_engine_module():
    from foldjet_engine.modules.mpnn import ProteinMPNN, ProteinMPNNConfig
    from foldjet_engine.modules.mpnn.dauparas import load_dauparas_state_dict

    from foldjet.models.design.hallucination import validate as v

    arrays = _haiku_arrays()
    state, neighbours = v.haiku_state_dict(arrays)
    assert neighbours == 48
    model = ProteinMPNN(
        ProteinMPNNConfig(k_neighbors=neighbours, neighbor_scale=30), backend="pytorch"
    )
    load_dauparas_state_dict(model, state)  # strict: every name and shape
    # a haiku linear is [in, out], a torch one [out, in]
    key = "protein_mpnn/~/W_e|w"
    assert torch.equal(state["W_e.weight"], torch.as_tensor(arrays[key]).T)
    assert torch.equal(
        state["W_s.weight"], torch.as_tensor(arrays["protein_mpnn/~/embed_token|W_s"])
    )
    arrays["protein_mpnn/~/stray|w"] = arrays[key]
    with pytest.raises(ValueError, match="not placed"):
        v.haiku_state_dict(arrays)


def _complex(target=6, binder=5):
    pos = torch.zeros(target + binder, 37, 3)
    mask = torch.zeros(target + binder, 37)
    mask[:, :5] = 1
    for r in range(target + binder):
        x = (r if r < target else r - target) * 3.8
        pos[r, :5] = torch.tensor([x, 0.0, 0.0]) + torch.arange(5)[:, None] * 0.1
    pos[target:, :, 1] += 3.0  # the binder lies 3 A beside the target
    return pos, mask


def test_interface_geometry():
    from foldjet.models.design.hallucination import validate as v

    pos, mask = _complex()
    held = v.held_residues(pos, mask, 6)
    assert held.shape == (5,) and bool(held.all())  # every binder residue is within 4 A
    assert v.interface_residues(pos, mask, 6) == 5
    assert v.backbone_clashes(pos, mask, 6) == 0.0  # CA-CA across the chains: 3.0+ A
    pos[6:, :, 1] = 2.0
    assert v.backbone_clashes(pos, mask, 6) > 0
    far = pos.clone()
    far[6:, :, 2] += 50.0
    assert v.interface_residues(far, mask, 6) == 0
    assert v.interface_pdae(far, mask, torch.zeros(11, 11), 6) is None
    pae = torch.full((11, 11), 5.0)
    value = v.interface_pdae(pos, mask, pae, 6)
    assert 0.0 < value <= 1.0


def test_pdae_is_the_best_anchored_tm_score():
    from foldjet.models.design.hallucination import validate as v

    pos, mask = _complex()
    good, bad = torch.zeros(11, 11), torch.full((11, 11), 25.0)
    assert v.interface_pdae(pos, mask, good, 6) == pytest.approx(1.0)
    assert v.interface_pdae(pos, mask, bad, 6) < v.interface_pdae(
        pos, mask, torch.full((11, 11), 5.0), 6
    )


def _prediction(plddt, iptm=0.8, ptm=0.7, alone=0.9, pae=3.0):
    from foldjet.models.design.hallucination import validate as v

    pos, mask = _complex()
    return v.Prediction(
        pos,
        mask,
        torch.full((11,), plddt),
        torch.full((11, 11), pae),
        ptm,
        iptm,
        torch.full((5,), alone),
        6,
    )


def test_filters_pass_fail_and_refuse_the_unknown():
    from foldjet.models.design.hallucination import validate as v

    settings = {
        "min_iptm_final": 0.7,
        "min_plddt_final": 0.7,
        "filters": {
            "pTM": {"threshold": 0.55},
            "i_pAE": {"threshold": 0.35, "higher": False},
            "Unbound_Binder_pLDDT": {"threshold": 0.8},
        },
    }
    filters = v.stage_filters(settings)
    assert [f.name for f in filters] == [
        "i_pTM",
        "pLDDT",
        "pTM",
        "i_pAE",
        "Unbound_Binder_pLDDT",
    ]
    failed, values = v.evaluate_filters(filters, _prediction(0.9))
    assert failed == [] and values["i_pAE"] == pytest.approx(3.0 / 31.0)
    failed, _ = v.evaluate_filters(
        filters, _prediction(0.6, iptm=0.5, alone=0.5, pae=20.0)
    )
    assert failed == ["i_pTM", "pLDDT", "i_pAE", "Unbound_Binder_pLDDT"]
    with pytest.raises(ValueError, match="not computed"):
        v.stage_filters({"filters": {"Surface_Hydrophobicity": {"threshold": 0.3}}})


def test_ensemble_credits_the_sets_that_did_not_run_with_the_best_value():
    from foldjet.models.design.hallucination import validate as v

    one = _prediction(0.6, iptm=0.4)
    mean = v.ensemble([one, _prediction(0.8, iptm=0.6)])
    assert float(mean.plddt[0]) == pytest.approx(0.7) and mean.iptm == pytest.approx(
        0.5
    )
    best = v.ensemble([one], count=4, higher=True)
    assert float(best.plddt[0]) == pytest.approx(
        (0.6 + 3) / 4
    ) and best.iptm == pytest.approx((0.4 + 3) / 4)
    low = v.ensemble([_prediction(0.6, pae=10.0)], count=4, higher=False)
    assert float(low.pae[0, 0]) == pytest.approx(10.0 / 4)
    assert float(low.plddt[0]) == pytest.approx(0.6 / 4)


def _validator(fold, **settings):
    from foldjet.models.design.hallucination import validate as v

    base = {
        "sequence_candidates": 4,
        "kept_sequences": 1,
        "enough_passing_sequences": 3,
        "min_iptm_final": 0.7,
        "min_plddt_final": 0.7,
        "validation_recycles": 3,
    }
    return v.Validator(None, fold, 3, {**base, **settings})


def test_validator_stops_a_candidate_at_the_first_failing_set_and_ranks_by_pdae(
    monkeypatch, tmp_path
):
    from foldjet.models.design.hallucination import validate as v

    calls = []

    def fake_redesign(*args, **kwargs):
        return ["AAAAA", "CCCCC", "DDDDD", "EEEEE"]

    monkeypatch.setattr(v, "redesign", fake_redesign)

    def fold(sequence, alone, index, recycles):
        calls.append((sequence[6:], alone, index, recycles))
        binder = sequence[6:] if not alone else sequence
        if binder == "CCCCC":  # bad at the first set
            return _prediction(0.4)
        # DDDDD refolds with a tight PAE (a better i_pDAE) than AAAAA
        return _prediction(0.9, pae=1.0 if binder == "DDDDD" else 8.0)

    validator = v.Validator(
        None,
        fold,
        3,
        {
            "sequence_candidates": 4,
            "kept_sequences": 1,
            "enough_passing_sequences": 0,
            "min_iptm_final": 0.7,
            "min_plddt_final": 0.7,
            "validation_recycles": 3,
            "filters": {"Unbound_Binder_pLDDT": {"threshold": 0.8}},
        },
        tmp_path,
    )
    pos, mask = _complex()
    kept = validator.run("d", pos, mask, "ARNDCQ", "WWWWW", torch.arange(11), seed=1)
    assert [c.sequence for c in kept] == ["DDDDD"]
    by = {row["sequence"]: row for row in validator.rows}
    assert by["CCCCC"]["outcome"] == "rejected" and by["CCCCC"]["models_run"] == 1
    assert by["AAAAA"]["models_run"] == 3 and by["AAAAA"]["outcome"] == "passed"
    assert all(rec == 3 for *_, rec in calls)
    assert (tmp_path / "candidates.csv").read_text().count("\n") == 5
    assert (tmp_path / "d_candidate3.pdb").read_text().startswith("ATOM")


def test_validator_gives_up_when_the_remaining_sets_cannot_save_a_candidate(
    monkeypatch,
):
    from foldjet.models.design.hallucination import validate as v

    monkeypatch.setattr(v, "redesign", lambda *a, **k: ["AAAAA"])
    seen = []

    def fold(sequence, alone, index, recycles):
        seen.append(index)
        return _prediction(
            0.9, iptm=0.1
        )  # i_pTM 0.1 of 3 sets: (0.1 + 2) / 3 = 0.70 -> still reachable? no: < 0.7

    validator = _validator(fold, filters={})
    pos, mask = _complex()
    # the confidence check itself fails at once on i_pTM 0.1 < 0.7
    assert (
        validator.run("d", pos, mask, "ARNDCQ", "WWWWW", torch.arange(11), seed=0) == []
    )
    assert seen == [0]


# ---- the refold capture --------------------------------------------------------------
class _StubTrunk(torch.nn.Module):
    """A capturable stand-in for AlphaFold: the same call shape, a few matmuls."""

    def __init__(self, width: int, seed: int = 0) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("w", torch.randn(width, 3, generator=generator))
        self.register_buffer("bias", torch.zeros(()))

    def forward(self, feats, *, soft_sequence, hard_sequence, num_recycles):
        from types import SimpleNamespace

        x = soft_sequence
        for _ in range(num_recycles + 1):
            x = torch.tanh(x + 0.01 * hard_sequence)
        rows = x @ self.w + self.bias
        length = rows.shape[0]
        return SimpleNamespace(
            positions=rows[:, None, :].expand(length, 37, 3).contiguous(),
            atom_mask=torch.ones(length, 37, device=rows.device),
            plddt=torch.sigmoid(rows.sum(-1)),
            pae=torch.abs(rows @ rows.T),
            ptm=torch.sigmoid(rows.mean()),
            iptm=torch.sigmoid(rows.std()),
        )


class _StubBank:
    """One flat-bank-shaped stand-in: `activate` shifts the stub's one buffer."""

    def __init__(self, model: _StubTrunk, count: int) -> None:
        self.model = model
        self.banks = list(range(count))
        self.index = 0

    def activate(self, index: int) -> None:
        if index != self.index:
            self.model.bias.fill_(float(index))
            self.index = index


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the capture needs a CUDA device"
)
def test_a_captured_refold_returns_what_the_eager_one_returns():
    """The graphs the stage replays must not change a value the filters judge on."""
    from foldjet.models.design.hallucination.targets import ValidationFold

    device = torch.device("cuda")
    width, target, binder = 20, 6, 5
    model = _StubTrunk(width).to(device)
    feats = {"seq_mask": torch.ones(target + binder, device=device)}
    target_onehot = torch.nn.functional.one_hot(
        torch.arange(target, device=device) % width, width
    ).float()
    letters = "ACDEFGHIKLMNPQRSTVWY"[:width]

    def build(*, graph: bool) -> ValidationFold:
        return ValidationFold(
            model,
            _StubBank(model, 2),
            feats=feats,
            target_onehot=target_onehot,
            letters=letters,
            width=width,
            device=device,
            graph=graph,
            blank=lambda size: {"seq_mask": torch.ones(size, device=device)},
        )

    eager, graphed = build(graph=False), build(graph=True)
    sequences = ["ACDEFGHIKLM"[: target + binder], "WYACDEFGHIK"[: target + binder]]
    for index in (0, 1, 0):
        for sequence in sequences:
            for alone in (False, True):
                text = sequence[target:] if alone else sequence
                want = eager(text if alone else sequence, alone, index, 2)
                got = graphed(text if alone else sequence, alone, index, 2)
                assert graphed.captured[alone] is not None, "the capture was refused"
                for name in ("positions", "atom_mask", "plddt", "pae"):
                    assert torch.equal(getattr(got, name), getattr(want, name)), (
                        f"{name} differs (alone={alone}, set={index})"
                    )
                assert got.ptm == want.ptm
                assert got.iptm == want.iptm


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the capture needs a CUDA device"
)
def test_a_replay_does_not_hand_back_the_previous_candidates_buffers():
    """The stage holds one prediction per set, so a replay's values are copies."""
    from foldjet.models.design.hallucination.targets import ValidationFold

    device = torch.device("cuda")
    width, target, binder = 20, 6, 5
    model = _StubTrunk(width, seed=3).to(device)
    fold = ValidationFold(
        model,
        _StubBank(model, 1),
        feats={"seq_mask": torch.ones(target + binder, device=device)},
        target_onehot=torch.nn.functional.one_hot(
            torch.arange(target, device=device) % width, width
        ).float(),
        letters="ACDEFGHIKLMNPQRSTVWY"[:width],
        width=width,
        device=device,
        graph=True,
    )
    bound = False
    first = fold("ACDEFGHIKLM", bound, 0, 1)
    kept = first.plddt.clone()
    second = fold("WYACDEFGHIK", bound, 0, 1)
    assert not torch.equal(second.plddt, kept), "both candidates fold the same"
    assert torch.equal(first.plddt, kept), "the first prediction was overwritten"


@needs_af2
def test_backend_line_counts_engine_modules_in_the_one_format():
    from foldjet.models.design.models.af2.connect import backend_modules
    from foldjet.models.design.shared import report

    taken = {}
    for block in range(2):  # a pair stack's five operations, then the MSA side
        for op in ("tri_mul_out", "tri_mul_in"):
            taken[f"evoformer.{block}.{op}"] = "cuda/residual"
        for op in ("tri_att_start", "tri_att_end", "pair_transition"):
            taken[f"evoformer.{block}.{op}"] = "cuda/residual"
        taken[f"opm.evoformer.{block}"] = "pytorch"
        taken[f"msa.evoformer.{block}.msa_att_row"] = "upstream"
    taken["ipa"] = "cuda"
    modules = backend_modules(taken)
    assert modules["TriangleMultiplicationAF2"] == "cuda x4"
    assert modules["OuterProductMean"] == "pytorch x2"
    assert modules["MSARowAttentionWithPairBias"] == "upstream x2"
    assert modules["IPA"] == "cuda x1"
    line = report.backends_line(
        "bindcraft2", modules, detail="AlphaFold 2 pair stack on engine kernels"
    )
    assert line.startswith("bindcraft2: backends: TriangleMultiplicationAF2=cuda x4, ")
    assert line.endswith("(AlphaFold 2 pair stack on engine kernels; Triton: none)")


def test_announce_says_once_after_entering():
    from contextlib import nullcontext

    from foldjet.models.design.hallucination.targets import _Announce

    calls = []
    with _Announce(nullcontext({"evoformer": 48}), lambda: calls.append(1)) as parts:
        assert parts == {"evoformer": 48}
        assert calls == [1]
