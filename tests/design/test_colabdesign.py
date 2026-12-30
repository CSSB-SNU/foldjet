"""ColabDesign's protocols on the one hallucination loop: losses, schedules, optimisers, loop.

Nothing here folds anything: the predictor is a stub whose outputs are smooth fixed
functions of the sequence, so the arithmetic of every term can be checked on its own.
``COLABDESIGN_RECORD_DIR`` (+ ``COLABDESIGN_AF2_WEIGHTS``, a ``params_model_1_multimer_v3.npz``
and a GPU) additionally compares the real network's per-step losses with a recorded run of
upstream ColabDesign (JAX) -- see ``test_against_upstream``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from foldjet.models.design.cli import colabdesign_options
from foldjet.models.design.hallucination import colabdesign as cd
from foldjet.models.design.hallucination import loop as hl
from foldjet.models.design.hallucination import optim, supervised
from foldjet.models.design.hallucination.colabdesign_setup import prep_pdb, prep_pos
from foldjet.models.design.hallucination.spec import Stage

DT = torch.float64


# --------------------------------------------------------------------------------
# the small things
# --------------------------------------------------------------------------------
def test_the_torch_free_command_line_names_match_the_library():
    assert colabdesign_options.PROTOCOLS == cd.PROTOCOLS
    assert colabdesign_options.SCHEDULES == cd.SCHEDULES
    assert colabdesign_options.OPTIMISERS == optim.OPTIMISERS


def test_protocol_weights_are_what_each_prep_function_leaves():
    w = cd.protocol_weights
    assert w("fixbb") == {
        "seq_ent": 0.0,
        "plddt": 0.0,
        "pae": 0.0,
        "exp_res": 0.0,
        "helix": 0.0,
        "dgram_cce": 1.0,
        "rmsd": 0.0,
        "fape": 0.0,
        "con": 0.0,
    }
    assert w("fixbb", copies=2)["i_con"] == 0.0 and w("fixbb", copies=2)["i_pae"] == 0.0
    assert w("hallucination")["con"] == 1.0 and "i_con" not in w("hallucination")
    assert w("hallucination", copies=2)["i_con"] == 1.0
    assert w("hallucination", copies=2, repeat=True).get("i_con") is None
    assert w("partial")["con"] == 1.0 and w("partial")["dgram_cce"] == 1.0
    binder = w("binder")
    assert binder["plddt"] == 0.1 and binder["i_con"] == 1.0 and "helix" not in binder
    redesign = w("binder", redesign=True)
    assert redesign["plddt"] == 0.0 and redesign["dgram_cce"] == 1.0
    with pytest.raises(ValueError, match="unknown ColabDesign protocol"):
        w("nope")


def test_spec_refuses_what_the_native_predictor_cannot_do():
    with pytest.raises(ValueError, match="no loss term"):
        cd.colabdesign_spec("fixbb", weights={"i_con": 1.0})
    with pytest.raises(ValueError, match="exp_res"):
        cd.colabdesign_spec("fixbb", weights={"exp_res": 0.5})
    spec = cd.colabdesign_spec("fixbb", weights={"fape": 2.0}, omit="C,W")
    assert (
        spec.weights["fape"] == 2.0 and spec.omit == "C,W" and spec.protocol == "fixbb"
    )
    assert spec.profile_hard and spec.stage_dropout and spec.alpha == 2.0


# --------------------------------------------------------------------------------
# the schedules: ColabDesign's design_* entry points
# --------------------------------------------------------------------------------
def upstream_design_values(
    iters,
    soft=0.0,
    e_soft=None,
    temp=1.0,
    e_temp=None,
    hard=0.0,
    e_hard=None,
    step=1.0,
    e_step=None,
):
    """``_af_design.design`` transcribed: the options of every step."""
    m = {
        "soft": [soft, e_soft],
        "temp": [temp, e_temp],
        "hard": [hard, e_hard],
        "step": [step, e_step],
    }
    m = {k: [s, (s if e is None else e)] for k, (s, e) in m.items()}
    out = []
    for i in range(iters):
        o = {}
        for k, (s, e) in m.items():
            o[k] = (
                e + (s - e) * (1 - (i + 1) / iters) ** 2
                if k == "temp"
                else s + (e - s) * ((i + 1) / iters)
            )
        o["lr_scale"] = o["step"] * ((1 - o["soft"]) + o["soft"] * o["temp"])
        out.append(o)
    return out


def test_design_3stage_is_three_stages_with_upstreams_ramps():
    stages = cd.schedule("design_3stage", iters=(7, 5, 3), models=5)
    assert [s.name for s in stages] == ["logits", "soft", "hard"]
    assert [s.iters for s in stages] == [7, 5, 3]
    want = [
        upstream_design_values(7, e_soft=1.0),
        upstream_design_values(5, soft=1.0, temp=1.0, e_temp=1e-2),
        upstream_design_values(3, soft=1.0, hard=1.0, temp=1e-2),
    ]
    for stage, rows in zip(stages, want, strict=True):
        for i, row in enumerate(rows):
            got = stage.values(i)
            assert got.soft == pytest.approx(row["soft"])
            assert got.hard == pytest.approx(row["hard"])
            assert got.temp == pytest.approx(row["temp"])
            assert got.lr_scale == pytest.approx(row["lr_scale"])
    logits, soft, hard = stages
    assert logits.ramp_recycles and logits.dropout
    assert not hard.dropout and hard.num_models == 5  # every parameter set, no dropout
    assert soft.num_models is None


def test_design_3stage_drops_a_stage_whose_count_is_zero():
    assert [s.name for s in cd.schedule("design_3stage", iters=(0, 4, 0))] == ["soft"]
    assert [s.iters for s in cd.schedule("design_3stage", iters=None)] == [100, 100, 10]


def test_single_stage_entry_points():
    assert cd.schedule("design_logits", iters=9)[0].soft == 0.0
    soft = cd.schedule("design_soft", iters=9)[0]
    assert (soft.soft, soft.temp) == (1.0, 1.0)
    hard = cd.schedule("design_hard", iters=9)[0]
    assert (hard.soft, hard.hard) == (1.0, 1.0)
    greedy = cd.schedule("design_semigreedy", iters=4, tries=6, end_tries=2)[0]
    assert greedy.kind == "semigreedy" and (greedy.tries, greedy.end_tries) == (6, 2)
    assert not greedy.dropout
    with pytest.raises(ValueError, match="unknown schedule"):
        cd.schedule("design_nope")


def test_pssm_semigreedy_halves_its_iterations_while_adding_models():
    stages = cd.schedule("design_pssm_semigreedy", iters=(10, 32), models=5)
    assert stages[0].keep_logits and stages[0].ramp_recycles
    greedy = stages[1:]
    # upstream: iters = 32; after the 1st and 2nd model count iters //= 2, then it stays
    assert [s.iters for s in greedy] == [32, 16, 8, 8, 8]
    assert [s.num_models for s in greedy] == [1, 2, 3, 4, 5]
    assert all(s.pssm and s.kind == "semigreedy" for s in greedy)
    flat = cd.schedule("design_pssm_semigreedy", iters=(10, 32), ramp_models=False)
    assert [s.iters for s in flat[1:]] == [32]
    no_soft = cd.schedule("design_pssm_semigreedy", iters=(0, 4), models=2)
    assert not any(
        s.pssm for s in no_soft
    )  # upstream only sets seq_logits after a soft stage


# --------------------------------------------------------------------------------
# optimisers
# --------------------------------------------------------------------------------
def test_adam_matches_optax_at_unit_step():
    g1 = torch.tensor([[0.5, -1.0], [2.0, 0.1]], dtype=DT)
    g2 = torch.tensor([[-0.3, 0.2], [1.0, -2.0]], dtype=DT)
    o = optim.Optimiser("adam", g1)
    b1, b2, eps = 0.9, 0.999, 1e-8
    mu = nu = torch.zeros_like(g1)
    for t, g in enumerate((g1, g2), 1):
        mu = b1 * mu + (1 - b1) * g
        nu = b2 * nu + (1 - b2) * g * g
        want = (mu / (1 - b1**t)) / ((nu / (1 - b2**t)).sqrt() + eps)
        torch.testing.assert_close(o(g), want)
    o.reset()  # a restart returns to step one
    torch.testing.assert_close(o(g1), g1 / (g1.abs() + eps))


def test_sgd_is_the_identity_and_the_others_have_state():
    assert optim.make_optimiser("sgd", torch.zeros(2, 2)) is None
    g = torch.ones(2, 2)
    ada = optim.Optimiser("adagrad", g)
    torch.testing.assert_close(ada(g), g * torch.rsqrt(torch.tensor(1.1 + 1e-7)))
    rms = optim.Optimiser("rmsprop", g)
    torch.testing.assert_close(rms(g), g * torch.rsqrt(torch.tensor(0.1 + 1e-8)))
    with pytest.raises(ValueError, match="not ported"):
        optim.Optimiser("adamw", g)
    with pytest.raises(ValueError, match="unknown optimiser"):
        optim.Optimiser("nonsense", g)


# --------------------------------------------------------------------------------
# kabsch, rmsd, fape, dgram_cce
# --------------------------------------------------------------------------------
def svd_kabsch(a, b):
    """``_np_kabsch`` as upstream writes it (SVD, last column flipped on a reflection)."""
    u, _, vh = torch.linalg.svd(a.T @ b)
    flip = torch.linalg.det(u @ vh) < 0
    last = torch.where(flip, -u[:, -1], u[:, -1])
    u = torch.cat([u[:, :-1], last[:, None]], dim=-1)
    return u @ vh


def random_rotation(gen):
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=DT))
    return q * torch.sign(torch.linalg.det(q))


@pytest.mark.parametrize("seed", range(4))
def test_kabsch_is_the_svd_rotation_and_its_gradient(seed):
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(40, 3, generator=gen, dtype=DT)
    b = (a + 0.3 * torch.randn(40, 3, generator=gen, dtype=DT)) @ random_rotation(gen)
    torch.testing.assert_close(
        supervised.kabsch(a, b), svd_kabsch(a, b), atol=1e-9, rtol=1e-9
    )
    p = (a + 0.1).requires_grad_()
    loss_j = (
        (supervised.kabsch(p - p.mean(0), b - b.mean(0)) @ torch.eye(3, dtype=DT))
        .pow(3)
        .sum()
    )
    loss_s = svd_kabsch(p - p.mean(0), b - b.mean(0)).pow(3).sum()
    (gj,) = torch.autograd.grad(loss_j, p)
    (gs,) = torch.autograd.grad(loss_s, p)
    torch.testing.assert_close(gj, gs, atol=1e-7, rtol=1e-7)


def test_kabsch_never_returns_a_reflection():
    gen = torch.Generator().manual_seed(7)
    a = torch.randn(25, 3, generator=gen, dtype=DT)
    mirror = torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=DT))
    r = supervised.kabsch(a, a @ mirror)
    assert torch.linalg.det(r).item() == pytest.approx(1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_kabsch_and_its_backward_capture_in_a_cuda_graph():
    a = torch.randn(30, 3, device="cuda", dtype=DT, requires_grad=True)
    b = torch.randn(30, 3, device="cuda", dtype=DT)

    def step():
        return torch.autograd.grad(supervised.kabsch(a, b).pow(2).sum(), a)[0]

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        eager = step().clone()
        for _ in range(2):
            step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = step()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, eager)


def backbone(n, gen, spread=4.0):
    """A chain of N, CA, C, O, CB atoms (atom37 columns) on a noisy helix-like path."""
    t = torch.arange(n, dtype=DT)
    ca = torch.stack([2.3 * torch.cos(1.7 * t), 2.3 * torch.sin(1.7 * t), 1.5 * t], -1)
    ca = ca + 0.2 * torch.randn(n, 3, generator=gen, dtype=DT)
    pos = torch.zeros(n, 37, 3, dtype=DT)
    for a, off in enumerate(
        [
            (-1.2, 0.5, 0.3),
            (0, 0, 0),
            (1.3, 0.6, -0.4),
            (1.5, 1.4, 0.2),
            (-0.5, -1.2, 0.9),
        ]
    ):
        pos[:, a] = (
            ca
            + torch.tensor(off, dtype=DT)
            + 0.05 * torch.randn(n, 3, generator=gen, dtype=DT)
        )
    mask = torch.zeros(n, 37, dtype=DT)
    mask[:, :5] = 1
    return pos, mask


def test_a_rigid_motion_of_the_native_backbone_costs_nothing():
    gen = torch.Generator().manual_seed(0)
    pos, mask = backbone(30, gen)
    moved = pos @ random_rotation(gen) + torch.tensor([3.0, -2.0, 5.0], dtype=DT)
    seq_mask = torch.ones(30, dtype=DT)
    rmsd, align = supervised.rmsd_loss(moved, pos, mask, seq_mask)
    assert rmsd.item() < 2e-4
    torch.testing.assert_close(align(moved), pos, atol=1e-8, rtol=0)
    fape = supervised.fape_loss(moved, pos, mask, seq_mask)
    assert fape.item() < 1e-4
    off = supervised.fape_loss(
        pos + 5 * torch.randn(30, 37, 3, generator=gen, dtype=DT), pos, mask, seq_mask
    )
    assert off.item() > 0.1


def test_dgram_cce_is_small_for_the_true_distogram_and_picks_ca_for_glycine():
    gen = torch.Generator().manual_seed(1)
    pos, mask = backbone(20, gen)
    aatype = torch.zeros(20, dtype=torch.long)  # alanine: CB
    beta, _w = supervised.pseudo_beta(aatype, pos, mask)
    torch.testing.assert_close(beta, pos[:, 3])
    gly = torch.full((20,), supervised.GLYCINE)
    beta_g, _ = supervised.pseudo_beta(gly, pos, mask)
    torch.testing.assert_close(beta_g, pos[:, 1])
    edges = torch.linspace(2.3125, 21.6875, 63, dtype=DT)
    distance = (beta[:, None] - beta[None]).square().sum(-1)
    true_bin = (distance[..., None] > edges.square()).sum(-1)
    sharp = 30.0 * F.one_hot(true_bin, 64).to(DT)
    seq_mask = torch.ones(20, dtype=DT)
    good = supervised.dgram_loss(sharp, aatype, pos, mask, seq_mask)
    bad = supervised.dgram_loss(torch.zeros_like(sharp), aatype, pos, mask, seq_mask)
    assert good.item() < 1e-6
    assert bad.item() == pytest.approx(math.log(64), rel=1e-6)


def test_copies_are_interchangeable_in_the_oligomer_losses():
    gen = torch.Generator().manual_seed(2)
    pos, mask = backbone(12, gen)
    true = torch.cat([pos, pos + torch.tensor([20.0, 0, 0], dtype=DT)])
    tmask = torch.cat([mask, mask])
    seq_mask = torch.ones(24, dtype=DT)
    pred = true + 0.4 * torch.randn(24, 37, 3, generator=gen, dtype=DT)
    a = supervised.fape_loss(pred, true, tmask, seq_mask, copies=2)
    perfect = supervised.fape_loss(true, true, tmask, seq_mask, copies=2)
    assert perfect.item() < 1e-4
    # (intra + inter) / copies: the inter-copy part is never negative
    intra = supervised.fape_loss(pred[:12], true[:12], tmask[:12], seq_mask[:12])
    assert a.item() >= intra.item() / 2 - 1e-12


def test_rmsd_of_the_rest_after_aligning_the_first_block():
    gen = torch.Generator().manual_seed(3)
    pos, mask = backbone(30, gen)
    seq_mask = torch.ones(30, dtype=DT)
    rotated = pos @ random_rotation(gen) + 7.0
    rotated[20:] += torch.tensor(
        [1.0, 0.0, 0.0], dtype=DT
    )  # the last ten residues drift 1 A
    rest, _ = supervised.rmsd_loss(
        rotated, pos, mask, seq_mask, first=20, include_first=False
    )
    assert rest.item() == pytest.approx(1.0, abs=0.05)
    whole, _ = supervised.rmsd_loss(rotated, pos, mask, seq_mask)
    assert whole.item() < rest.item()


# --------------------------------------------------------------------------------
# the loop, protocol by protocol, on a stub predictor
# --------------------------------------------------------------------------------
class StubOutput:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class StubAF2:
    """Every output a smooth, fixed function of the sequence it is handed."""

    def __init__(self, n):
        g = torch.Generator().manual_seed(0)
        self.proj = torch.randn(20, 8, generator=g, dtype=DT) / 4
        self.bins = torch.linspace(-2, 2, 64, dtype=DT)
        self.n = n
        self.seen = []

    def __call__(self, feats, *, soft_sequence, num_recycles=1, **_):
        self.seen.append(soft_sequence.detach().clone())
        assert soft_sequence.shape[0] == self.n
        h = torch.tanh(soft_sequence @ self.proj)
        pair = h @ h.T
        coords = torch.stack([h[:, 0], h[:, 1], h[:, 2]], -1) * 10
        offsets = torch.stack(
            [
                torch.cos(torch.arange(37, dtype=DT)),
                torch.sin(1.3 * torch.arange(37, dtype=DT)),
                0.2 * torch.arange(37, dtype=DT),
            ],
            -1,
        )
        return StubOutput(
            positions=coords[:, None] + offsets[None],
            atom_mask=torch.ones(self.n, 37, dtype=DT),
            plddt=torch.sigmoid(h.sum(-1)),
            pae=30 * torch.sigmoid(-pair),
            ptm=torch.sigmoid(pair.mean()),
            iptm=torch.sigmoid(pair.mean() - 1),
            distogram_logits=pair[..., None] * self.bins
            + torch.linspace(2, -2, 64, dtype=DT),
        )


def native(n, seed=5):
    gen = torch.Generator().manual_seed(seed)
    pos, mask = backbone(n, gen)
    return pos, mask


def make(
    protocol,
    *,
    design_len,
    copies=1,
    target_len=0,
    weights=None,
    fix=None,
    pos=None,
    repeat=False,
    homo=False,
    redesign=False,
    optimiser="sgd",
    **fields,
):
    sup_n = design_len * copies if pos is None else len(pos)
    true = (
        native(sup_n + (target_len if redesign else 0))
        if protocol != "hallucination"
        else (None, None)
    )
    spec = cd.colabdesign_spec(
        protocol,
        copies=copies,
        redesign=redesign,
        repeat=repeat,
        weights=weights,
        optimiser=optimiser,
        **fields,
    )
    lengths = (
        (target_len, design_len)
        if protocol == "binder"
        else ((design_len * copies,) if repeat else (design_len,) * copies)
    )
    n = sum(lengths)
    asym = torch.cat([torch.full((k,), i) for i, k in enumerate(lengths)])
    fix_rows = fix_one = None
    if fix is not None:
        fix_rows = torch.as_tensor(fix)
        fix_one = F.one_hot(torch.arange(len(fix)) % 20, 20).to(DT)
    proto = cd.Protocol(
        name=protocol,
        design_len=design_len,
        target_len=target_len,
        copies=copies,
        repeat=repeat,
        homooligomer=homo,
        asym_id=asym,
        pos=None if pos is None else torch.as_tensor(pos),
        true_positions=true[0],
        true_mask=true[1],
        redesign=redesign,
        fix_rows=fix_rows,
        fix_onehot=fix_one,
        chain_lengths=tuple(lengths),
    )
    model = StubAF2(n)
    loop = hl.Hallucination(
        model,
        {},
        spec=spec,
        target_aatype=torch.arange(target_len) % 20,
        binder_len=design_len,
        residue_index=hl.default_residue_index(target_len, design_len)
        if target_len
        else torch.cat([torch.arange(k) + 60 * i for i, k in enumerate(lengths)]),
        seed=0,
        device=None,
        dtype=DT,
        protocol=proto,
    )
    return loop, model, proto


def step_values():
    return Stage("logits", 4, soft=0.0, end_soft=1.0, dropout=False)


def run_steps(loop, n=3):
    stage = step_values()
    for i in range(n):
        loop.gradient_step(stage, stage.values(i))
    return loop.log


def test_hallucination_sums_the_unsupervised_terms_over_the_chain():
    loop, _, _ = make("hallucination", design_len=14)
    log = run_steps(loop)
    assert set(log[0].losses) == {"seq_ent", "plddt", "pae", "exp_res"} - {
        "exp_res"
    } | {"helix", "con"}
    w = loop.spec.weights
    total = sum(log[0].losses[k] * w[k] for k in log[0].losses)
    assert log[0].loss == pytest.approx(total)
    assert log[1].loss != log[0].loss  # the parameters moved


def test_an_oligomer_adds_the_interface_terms_and_tiles_the_sequence():
    loop, model, _ = make("hallucination", design_len=9, copies=2, homo=True)
    log = run_steps(loop)
    assert {"i_pae", "i_con"} <= set(log[0].losses)
    seq = model.seen[0]
    assert seq.shape == (18, 20)
    torch.testing.assert_close(seq[:9], seq[9:])  # both copies read the same parameters
    assert loop.copies == 2 and loop.design_slice == slice(0, 9)


def test_a_repeat_is_one_chain_with_no_interface():
    loop, _, _ = make("hallucination", design_len=8, copies=3, repeat=True)
    log = run_steps(loop)
    assert "i_con" not in log[0].losses and loop.chain_lengths == (24,)


def test_fixbb_adds_the_supervised_terms_and_all_stay_finite():
    loop, _, _ = make("fixbb", design_len=15)
    log = run_steps(loop)
    assert {"fape", "dgram_cce", "rmsd"} <= set(log[0].losses)
    assert all(math.isfinite(v) for r in log for v in r.losses.values())
    # fixbb's weights: dgram_cce 1, rmsd 0, fape 0
    assert log[0].loss == pytest.approx(
        log[0].losses["dgram_cce"] + 0.0 * log[0].losses["rmsd"]
    )


def test_a_zero_weight_term_is_logged_but_carries_no_gradient():
    loop, _, _ = make("fixbb", design_len=15)
    with_zero = run_steps(loop, 2)
    loop2, _, _ = make("fixbb", design_len=15, weights={"rmsd": 1e-30})
    run_steps(loop2, 2)
    torch.testing.assert_close(loop.params, loop2.params, atol=1e-12, rtol=0)
    assert with_zero[0].losses["rmsd"] > 0


def test_fixed_positions_are_native_everywhere_and_never_move():
    loop, model, proto = make("fixbb", design_len=15, fix=[0, 1, 5, 6])
    before = loop.params.clone()
    run_steps(loop)
    seen = model.seen[0]
    torch.testing.assert_close(seen[proto.fix_rows], proto.fix_onehot)
    free = torch.tensor([i for i in range(15) if i not in (0, 1, 5, 6)])
    assert not torch.equal(loop.params[free], before[free])
    torch.testing.assert_close(loop.params[proto.fix_rows], before[proto.fix_rows])
    # the held rows add no entropy either
    mask = proto.fixed_mask(loop.params)
    assert mask.sum().item() == 11


def test_mutations_skip_fixed_positions_and_start_from_the_native_amino_acid():
    loop, _, proto = make("fixbb", design_len=12, fix=[2, 3])
    index = torch.zeros(12, dtype=torch.long).numpy()
    plddt = np.full(12, 0.5)
    free = np.array([i not in (2, 3) for i in range(12)])
    for _ in range(30):
        mutant = loop.mutate(index, plddt)
        assert (
            mutant[2] == proto.fix_onehot[0].argmax()
            and mutant[3] == proto.fix_onehot[1].argmax()
        )
        assert (
            mutant[free] != 0
        ).sum() <= 1  # one point mutation, never at a fixed row


def test_partial_reads_the_chosen_rows_and_masks_them_out_of_the_unsupervised_terms():
    pos = list(range(4, 12))
    loop, _, proto = make("partial", design_len=20, pos=pos)
    log = run_steps(loop)
    assert {"dgram_cce", "fape", "rmsd", "con", "plddt"} <= set(log[0].losses)
    # the unsupervised pLDDT averages the OTHER residues
    seq = loop.sequence(loop.params, step_values().values(0))
    out = loop.forward(seq["pseudo"], models=[0], hard=seq["hard"])
    losses = loop.losses(out, seq, 1.0)
    keep = torch.ones(20, dtype=DT)
    keep[pos] = 0
    expected = ((1 - out.plddt) * keep).sum() / keep.sum()
    assert losses["plddt"].item() == pytest.approx(expected.item())
    assert proto.pos.tolist() == pos


def test_binder_redesign_adds_the_binder_terms_after_aligning_the_target():
    loop, _, _ = make("binder", design_len=10, target_len=12, redesign=True)
    log = run_steps(loop)
    assert {"rmsd", "dgram_cce", "fape", "i_con", "con"} <= set(log[0].losses)
    assert loop.spec.weights["plddt"] == 0.0 and loop.spec.weights["dgram_cce"] == 1.0


def test_binder_without_redesign_is_the_existing_binder_library():
    loop, _, _ = make("binder", design_len=10, target_len=12)
    log = run_steps(loop)
    assert set(log[0].losses) == {"plddt", "pae", "con", "i_con", "i_pae", "seq_ent"}
    assert loop.spec.weights["i_con"] == 1.0 and loop.spec.weights["plddt"] == 0.1


def test_adam_runs_in_the_loop_and_a_restart_forgets_its_state():
    loop, _, _ = make("hallucination", design_len=10, optimiser="adam")
    run_steps(loop)
    assert loop.optimiser is not None and loop.optimiser.count.item() == 3
    loop.restart(0)
    assert loop.optimiser.count.item() == 0 and not loop.optimiser.first.any()


def test_ramped_recycles_follow_upstream_and_are_restored():
    loop, _, _ = make("hallucination", design_len=8, num_recycles=3)
    stage = Stage(
        "logits", 6, soft=0.0, end_soft=1.0, ramp_recycles=True, dropout=False
    )
    seen = []
    original = loop.gradient_step

    def spy(*a, **k):
        seen.append(loop.num_recycles)
        return original(*a, **k)

    loop.gradient_step = spy
    loop.run_stage(stage)
    assert seen == [round(3 * (i + 1) / 6) for i in range(6)]
    assert loop.num_recycles == 3


def test_a_stage_may_average_several_parameter_sets():
    chosen = []
    loop, _, _ = make(
        "hallucination", design_len=8, model_count=3, num_models=1, sample_models=False
    )
    loop.select_models = chosen.append
    stage = Stage("hard", 2, soft=1.0, hard=1.0, temp=1e-2, dropout=False, num_models=3)
    loop.run_stage(stage)
    loop.flush()
    assert chosen == [[0], [1], [2], [0], [1], [2]]
    assert loop.num_models == 1  # restored after the stage
    assert len(loop.log) == 2 and loop.log[0].models == [0, 1, 2]


def test_semigreedy_ramps_its_tries_and_uses_the_kept_pssm():
    loop, _, _ = make("hallucination", design_len=10)
    loop.run_stage(
        Stage("logits", 3, soft=0.0, end_soft=1.0, dropout=False, keep_logits=True)
    )
    assert loop.pssm_logits is not None and loop.pssm_logits.shape == (10, 20)
    calls = []
    original = loop.predict

    def spy(index, *, models):
        calls.append(1)
        return original(index, models=models)

    loop.predict = spy
    stage = Stage(
        "sg", 2, kind="semigreedy", tries=2, end_tries=4, dropout=False, pssm=True
    )
    loop.run_stage(stage)
    # one predict for the start, then int(2 + 2 * 1/2) = 3 tries and int(2 + 2 * 2/2) = 4 tries
    assert len(calls) == 1 + 3 + 4


# --------------------------------------------------------------------------------
# reading structures
# --------------------------------------------------------------------------------
def test_prep_pos_reads_ranges_chains_and_whole_chains():
    idx = {
        "residue": np.array([1, 2, 3, 4, 1, 2, 3]),
        "chain": np.array(list("AAAABBB")),
    }
    assert prep_pos("2-3", idx).tolist() == [1, 2]
    assert prep_pos("1,B2", idx).tolist() == [0, 5]
    assert prep_pos("B", idx).tolist() == [4, 5, 6]
    assert prep_pos("A4-4,B1-2", idx).tolist() == [3, 4, 5]
    with pytest.raises(ValueError, match="not found"):
        prep_pos("9", idx)


def write_pdb(
    path: Path, chains: dict[str, int], *, skip_n: tuple[str, int] | None = None
) -> None:
    lines, serial = [], 1
    for ci, (chain, n) in enumerate(chains.items()):
        for r in range(1, n + 1):
            for a, name in enumerate(["N", "CA", "C", "O"]):
                if skip_n == (chain, r) and name == "N":
                    continue
                x = 3.8 * r + a * 0.9
                lines.append(
                    f"ATOM  {serial:5d} {name:<4s} ALA {chain}{r:4d}    {x:8.3f}{ci * 30.0 + a:8.3f}{r * 0.5:8.3f}  1.00  0.00           {name[0]:>2s}"
                )
                serial += 1
        lines.append("TER")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def test_prep_pdb_numbers_chains_with_a_gap_drops_residues_without_n_and_rebuilds_cb(
    tmp_path,
):
    pdb = tmp_path / "x.pdb"
    write_pdb(pdb, {"A": 6, "B": 4}, skip_n=("A", 3))
    out = prep_pdb(pdb, ["A", "B"])
    assert out["lengths"] == [5, 4]  # residue 3 of A has no N
    assert out["idx"]["residue"].tolist() == [1, 2, 4, 5, 6, 1, 2, 3, 4]
    # chain B starts 50 past A's last residue index (6)
    assert out["residue_index"].tolist() == [1, 2, 4, 5, 6, 57, 58, 59, 60]
    assert out["mask"][
        :, 3
    ].all()  # CB was rebuilt for every residue (alanines here have none)
    assert np.isfinite(out["positions"]).all()


def test_the_writer_names_chains_from_the_loops_chain_lengths():
    from foldjet.models.design.hallucination.designs import _pdb_text

    n = 5
    payload = {
        "positions": np.arange(n * 37 * 3, dtype=np.float32).reshape(n, 37, 3),
        "atom_mask": np.ones((n, 37), np.float32),
        "aatype": "AAAAA",
        "target_len": 0,
        "chain_lengths": [2, 3],
    }
    text = _pdb_text(payload)
    chains = {line[21] for line in text.splitlines() if line.startswith("ATOM")}
    assert chains == {"A", "B"}
    first_b = next(
        line
        for line in text.splitlines()
        if line.startswith("ATOM") and line[21] == "B"
    )
    assert int(first_b[22:26]) == 1  # numbering restarts per chain
    legacy = _pdb_text({**payload, "target_len": 2, "chain_lengths": None})
    assert {line[21] for line in legacy.splitlines() if line.startswith("ATOM")} == {
        "A",
        "B",
    }


# --------------------------------------------------------------------------------
# the real network against recorded upstream runs (GPU; see the module docstring)
# --------------------------------------------------------------------------------
RECORDS = os.environ.get("COLABDESIGN_RECORD_DIR")
WEIGHTS = os.environ.get("COLABDESIGN_AF2_WEIGHTS")


@pytest.mark.skipif(
    not (RECORDS and WEIGHTS and torch.cuda.is_available()),
    reason="needs recorded upstream runs, AF2 weights and a GPU",
)
@pytest.mark.parametrize("name", ["fixbb", "hallucination", "binder"])
def test_against_upstream(name):
    record = np.load(Path(RECORDS) / f"upstream_{name}.npz", allow_pickle=True)
    ours = np.load(Path(RECORDS) / f"foldjet_{name}.npz", allow_pickle=True)
    np.testing.assert_allclose(
        ours["p0"].reshape(record["p0"].shape), record["p0"], atol=1e-12
    )
    np.testing.assert_allclose(
        ours["log_loss"][:12], record["log_loss"][:12], rtol=2e-3, atol=2e-3
    )
