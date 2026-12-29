"""BindCraft in PyTorch: the losses against the recorded JAX trajectory, and the loop.

The AF2 network is being built separately, so nothing here folds anything. The losses
are checked against ``.npz`` dumps of a real BindCraft trajectory (PD-L1 chain A + a
100-residue binder, ``default_4stage_multimer.json``, seed 0, one recycle), recorded
by instrumenting the vendored BindCraft without changing its behaviour: at each dumped
step the dump holds the AF2 head outputs the JAX program saw and every loss value it
computed. Point ``BINDCRAFT_RECORD_DIR`` at the dump directory to run those; the rest
-- gradients, the schedule, the stub loop -- always runs.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from foldjet.design import bindcraft as bc
from foldjet.design import readout as ro
from foldjet.design.hallucination import loop as hl
from foldjet.design.hallucination import losses as bl

#: One or more (``:``-separated) directories of recorded steps. The first is expected
#: to be a full ``default_4stage_multimer`` trajectory, which is what the schedule
#: test reads; any further one only has to carry its own steps.
RECORD_DIRS = [p for p in os.environ.get("BINDCRAFT_RECORD_DIR", "").split(":") if p]

#: BindCraft's ``settings_advanced/default_4stage_multimer.json``, the parts the
#: design step reads.
DEFAULT_4STAGE = {
    "omit_AAs": "C",
    "soft_iterations": 75,
    "temporary_iterations": 45,
    "hard_iterations": 5,
    "greedy_iterations": 15,
    "greedy_percentage": 1,
    "weights_plddt": 0.1,
    "weights_pae_intra": 0.4,
    "weights_pae_inter": 0.1,
    "weights_con_intra": 1.0,
    "weights_con_inter": 1.0,
    "intra_contact_distance": 14.0,
    "inter_contact_distance": 20.0,
    "intra_contact_number": 2,
    "inter_contact_number": 2,
    "weights_helicity": -0.3,
    "use_i_ptm_loss": True,
    "weights_iptm": 0.05,
    "use_rg_loss": True,
    "weights_rg": 0.3,
    "use_termini_distance_loss": False,
    "weights_termini_loss": 0.1,
    "num_recycles_design": 1,
}


# --------------------------------------------------------------------------------
# the AF2 output contract, as a stub
# --------------------------------------------------------------------------------
class StubOutput:
    """The fields of ``foldjet.design.af2.AF2Output`` the losses read."""

    def __init__(self, **kw: torch.Tensor) -> None:
        for k, v in kw.items():
            setattr(self, k, v)


def plddt_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """AlphaFold's pLDDT head, as the AF2 contract hands it over (0..1)."""
    num_bins = logits.shape[-1]
    width = 1.0 / num_bins
    centers = torch.arange(
        0.5 * width, 1.0, width, dtype=logits.dtype, device=logits.device
    )
    return (F.softmax(logits, dim=-1) * centers).sum(-1)


def pae_from_logits(logits: torch.Tensor, breaks: torch.Tensor) -> torch.Tensor:
    """AlphaFold's expected aligned error, in angstrom."""
    step = breaks[1] - breaks[0]
    centers = breaks + step / 2
    centers = torch.cat([centers, (centers[-1] + step)[None]])
    return (F.softmax(logits, dim=-1) * centers).sum(-1)


# --------------------------------------------------------------------------------
# the recorded trajectory
# --------------------------------------------------------------------------------
def record_steps() -> list[Path]:
    return [p for d in RECORD_DIRS for p in sorted(Path(d).glob("step_*.npz"))]


def load_step(path: Path, dtype=torch.float64):
    z = np.load(path)
    meta = json.loads(str(z["_losses_json"]))
    t = lambda k: torch.as_tensor(z[k], dtype=dtype)
    binder_len = int(z["seq_binder_logits"].shape[-2])
    n = int(z["seq_mask"].shape[0])
    out = StubOutput(
        positions=t("atom_positions"),
        atom_mask=t("atom_mask"),
        plddt=plddt_from_logits(t("plddt_logits")),
        pae=pae_from_logits(t("pae_logits"), t("pae_breaks")),
        ptm=torch.tensor(meta["log"]["ptm"], dtype=dtype),
        iptm=torch.tensor(meta["log"]["i_ptm"], dtype=dtype),
        distogram_logits=t("dgram_logits"),
    )
    # the dump says which of the optional terms that trajectory switched on
    settings = {**DEFAULT_4STAGE, "use_termini_distance_loss": "NC" in meta["losses"]}
    spec = bc.spec_from_settings(settings)
    layout = bl.Layout(
        target_len=n - binder_len,
        binder_len=binder_len,
        offset=bl.offset_from_residue_index(
            torch.as_tensor(z["residue_index"], dtype=dtype)
        ),
        hotspot=torch.as_tensor(z["hotspot"]) if "hotspot" in z else None,
        seq_mask=torch.as_tensor(z["seq_mask"], dtype=dtype),
    )
    return z, meta, out, spec, layout


@pytest.mark.skipif(not record_steps(), reason="no recorded BindCraft trajectory")
def test_every_loss_term_matches_the_recorded_trajectory(capsys):
    """Every term, on the AF2 outputs the JAX program saw, against its own value."""
    diffs: dict[str, list[float]] = {}
    for path in record_steps():
        z, meta, out, spec, layout = load_step(path)
        losses = bl.binder_losses(
            out,
            spec,
            layout,
            seq_logits=torch.as_tensor(z["seq_binder_logits"], dtype=torch.float64),
            temp=float(z["opt_temp"]),
            exp_res_logits=torch.as_tensor(z["exp_res_logits"], dtype=torch.float64),
        )
        losses["loss"] = bl.weighted_total(losses, meta["weights"])
        truth = dict(meta["losses"])
        truth["loss"] = meta["loss"]
        for k, v in truth.items():
            diffs.setdefault(k, []).append(float(losses[k]) - v)
            diffs.setdefault(f"{k}:rel", []).append(
                (float(losses[k]) - v) / max(abs(v), 1e-8)
            )
    lines = ["", f"{'term':<12}{'rms':>12}{'max':>12}{'max rel':>12}"]
    for k in sorted(k for k in diffs if not k.endswith(":rel")):
        a = np.array(diffs[k])
        rel = np.abs(np.array(diffs[f"{k}:rel"])).max()
        rms, worst = np.sqrt((a**2).mean()), np.abs(a).max()
        lines.append(f"{k:<12}{rms:>12.3e}{worst:>12.3e}{rel:>12.3e}")
    with capsys.disabled():
        print("\n".join(lines))  # noqa: T201 -- the table is the point of the test
    for k in (k for k in diffs if not k.endswith(":rel")):
        assert np.abs(np.array(diffs[k])).max() < 2e-5, k


@pytest.mark.skipif(not record_steps(), reason="no recorded BindCraft trajectory")
def test_sequence_parameterisation_matches_the_recorded_trajectory():
    """``soft_seq`` reproduces the sequence AF2 was actually handed, at every dump."""
    for path in record_steps():
        z = np.load(path)
        params = torch.as_tensor(z["params_before"], dtype=torch.float64)[0]
        # a greedy step goes through ``predict``, which re-sets the sequence with no
        # bias at all; the gradient stages carry the trajectory's own
        predicting = float(z["opt_hard"]) == 1.0 and float(z["opt_soft"]) == 0.0
        seq = hl.soft_sequence(
            params,
            None if predicting else torch.as_tensor(z["bias"], dtype=torch.float64),
            alpha=float(z["opt_alpha"]),
            temp=float(z["opt_temp"]),
            soft=float(z["opt_soft"]),
            hard=float(z["opt_hard"]),
        )
        for k in ("logits", "soft", "hard", "pseudo"):
            theirs = torch.as_tensor(z[f"seq_binder_{k}"], dtype=torch.float64)[0]
            assert torch.allclose(seq[k], theirs, atol=1e-6), (path.name, k)


@pytest.mark.skipif(not record_steps(), reason="no recorded BindCraft trajectory")
def test_gradient_normalisation_and_update_match_the_recorded_trajectory():
    """``norm_seq_grad`` plus the SGD step reproduce the parameters of the next step.

    In float32, which is the dtype upstream normalises and steps in (its parameters
    are numpy float64 only until the first update promotes them): the count of live
    positions comes out of a *squared* gradient, and in float64 the entries that
    underflow to zero in float32 survive and change it -- late in a trajectory that
    is half the positions.
    """
    for path in record_steps():
        z = np.load(path)
        if "grad_raw" not in z:
            continue
        before = torch.as_tensor(z["params_before"])[0].to(torch.float32)
        after = torch.as_tensor(z["params_after"])[0].to(torch.float32)
        grad = torch.as_tensor(z["grad_raw"])[0]
        theirs = torch.as_tensor(z["grad_applied"])[0]
        assert grad.dtype == torch.float32
        ours = hl.norm_seq_grad(grad)
        assert torch.allclose(ours, theirs, atol=1e-6), path.name
        soft, temp = float(z["opt_soft"]), float(z["opt_temp"])
        lr_scale = (1 - soft) + soft * temp
        step = before - hl.DEFAULT_LEARNING_RATE * lr_scale * ours
        assert torch.allclose(step, after, atol=1e-7), path.name


@pytest.mark.skipif(not RECORD_DIRS, reason="no recorded BindCraft trajectory")
def test_schedule_matches_the_recorded_trajectory():
    """The soft/hard/temp of every one of BindCraft's 140 steps, step for step."""
    z = np.load(Path(RECORD_DIRS[0]) / "schedule.npz")
    rows = json.loads(str(z["table"]))
    schedule = list(hl.stage_trajectory(bc.four_stage_schedule(DEFAULT_4STAGE, 100)))
    assert len(schedule) == len(rows)
    for row, (_, values) in zip(rows, schedule, strict=True):
        if row["k"] >= 125:  # the greedy stage keeps the options of the one-hot stage
            continue
        assert math.isclose(values.soft, row["opt"]["soft"], abs_tol=1e-6), row["k"]
        assert math.isclose(values.temp, row["opt"]["temp"], abs_tol=1e-6), row["k"]
        assert math.isclose(values.hard, row["opt"]["hard"], abs_tol=1e-6), row["k"]


@pytest.mark.skipif(not RECORD_DIRS, reason="no recorded BindCraft trajectory")
def test_initial_sequence_and_model_sampling_match_the_recorded_trajectory():
    """Seeded the way upstream seeds, the draws come out in the same order."""
    z = np.load(Path(RECORD_DIRS[0]) / "schedule.npz")
    rows = json.loads(str(z["table"]))
    rng = np.random.RandomState(0)  # one private stream: the init draw, then the sampling
    params = hl.initial_sequence(100, rng=rng, dtype=torch.float64)
    first = torch.as_tensor(z["params_before"][0], dtype=torch.float64)[0]
    assert torch.allclose(params, first, atol=1e-12)
    loop = hl.Hallucination.__new__(hl.Hallucination)
    loop.num_models, loop.model_count, loop.sample_models = 1, 5, True
    loop.rng = rng
    for row in rows[:125]:
        assert loop.model_numbers() == row["models"], row["k"]


# --------------------------------------------------------------------------------
# the losses on their own: gradients
# --------------------------------------------------------------------------------
def _dgram(n: int = 4, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, n, 64, generator=g, dtype=torch.float64)
    return (x + x.transpose(0, 1)).requires_grad_(requires_grad=True)


def test_gradcheck_contact_map_loss():
    x = _dgram()
    assert torch.autograd.gradcheck(
        lambda d: bl.contact_map_loss(d, cutoff=14.0, binary=False), (x,)
    )
    assert torch.autograd.gradcheck(
        lambda d: bl.contact_map_loss(d, cutoff=6.0, binary=True), (x,)
    )


def test_gradcheck_contact_loss():
    x = _dgram(5)
    offset = bl.offset_from_residue_index(torch.arange(5, dtype=torch.float64))
    mask = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    spec = bl.ContactSpec(num=2, cutoff=14.0, binary=False, seqsep=2)
    assert torch.autograd.gradcheck(
        lambda d: bl.contact_loss(d, offset, spec, mask_1d=mask, mask_1b=mask), (x,)
    )


def test_gradcheck_helix_loss():
    x = _dgram(6)
    offset = bl.offset_from_residue_index(torch.arange(6, dtype=torch.float64))
    block = bl.binder_block_mask(2, 4, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda d: bl.helix_loss(d, offset, block), (x,))


def _leaf(x: torch.Tensor) -> torch.Tensor:
    return x.requires_grad_(requires_grad=True)


def test_gradcheck_pae_plddt_and_exp_res():
    g = torch.Generator().manual_seed(1)
    pae = _leaf(torch.rand(6, 6, generator=g, dtype=torch.float64) * 30)
    mask = torch.tensor([0.0, 0, 0, 1, 1, 1], dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda p: bl.pae_loss(p, mask_1d=mask), (pae,))
    assert torch.autograd.gradcheck(
        lambda p: bl.pae_loss(p, mask_1d=mask, mask_1b=1 - mask), (pae,)
    )
    plddt = _leaf(torch.rand(6, generator=g, dtype=torch.float64))
    assert torch.autograd.gradcheck(lambda p: bl.plddt_loss(p, mask), (plddt,))
    logits = _leaf(torch.randn(6, 37, generator=g, dtype=torch.float64))
    assert torch.autograd.gradcheck(
        lambda p: bl.experimentally_resolved_loss(p, mask), (logits,)
    )


def test_gradcheck_rg_and_termini():
    g = torch.Generator().manual_seed(2)
    ca = _leaf(torch.randn(8, 3, generator=g, dtype=torch.float64) * 8)
    assert torch.autograd.gradcheck(bl.radius_of_gyration_loss, (ca,))
    assert torch.autograd.gradcheck(bl.termini_distance_loss, (ca,))
    # the other side of the hinge, where the ReLU of the ELU is flat
    near = _leaf(torch.randn(8, 3, generator=g, dtype=torch.float64) * 0.5)
    assert torch.autograd.gradcheck(bl.termini_distance_loss, (near,))


def test_gradcheck_sequence_entropy_and_iptm():
    g = torch.Generator().manual_seed(3)
    logits = _leaf(torch.randn(7, 20, generator=g, dtype=torch.float64))
    assert torch.autograd.gradcheck(
        lambda x: bl.sequence_entropy_loss(x, 0.5), (logits,)
    )
    iptm = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(bl.interface_ptm_loss, (iptm,))


def test_gradcheck_binder_losses_end_to_end():
    """The whole loss, differentiated through every term at once."""
    n, binder = 6, 4
    g = torch.Generator().manual_seed(4)
    dgram = _dgram(n, seed=5)
    pae = _leaf(torch.rand(n, n, generator=g, dtype=torch.float64) * 30)
    plddt = _leaf(torch.rand(n, generator=g, dtype=torch.float64))
    pos = _leaf(torch.randn(n, 37, 3, generator=g, dtype=torch.float64) * 8)
    iptm = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    spec = bc.spec_from_settings({**DEFAULT_4STAGE, "use_termini_distance_loss": True})
    layout = bl.Layout(
        target_len=n - binder,
        binder_len=binder,
        offset=bl.offset_from_residue_index(torch.arange(n, dtype=torch.float64)),
    )

    def total(dgram, pae, plddt, pos, iptm) -> torch.Tensor:
        out = StubOutput(
            distogram_logits=dgram, pae=pae, plddt=plddt, positions=pos, iptm=iptm
        )
        return bl.weighted_total(bl.binder_losses(out, spec, layout), spec.weights)

    assert torch.autograd.gradcheck(total, (dgram, pae, plddt, pos, iptm))


# --------------------------------------------------------------------------------
# the losses on their own: values
# --------------------------------------------------------------------------------
def test_min_k_averages_the_k_smallest_of_the_mask():
    x = torch.tensor([[5.0, 1.0, 3.0, 2.0]])
    mask = torch.tensor([[True, False, True, True]])
    assert float(bl.min_k(x, 2, mask)) == pytest.approx((2.0 + 3.0) / 2)
    assert float(bl.min_k(x, 2)) == pytest.approx((1.0 + 2.0) / 2)
    assert float(bl.min_k(x, float("inf"), mask)) == pytest.approx(10.0 / 3)
    empty = torch.zeros_like(mask)
    assert float(bl.min_k(x, 2, empty)) == 0.0


def test_contact_map_loss_limits():
    """A distogram certain of a short distance has no contact loss, and vice versa."""
    logits = torch.full((1, 1, 64), -30.0)
    logits[..., 1] = 30.0  # all the mass just above 2.3 angstrom
    assert float(bl.contact_map_loss(logits, cutoff=14.0, binary=True)) < 1e-6
    assert float(bl.contact_map_loss(logits, cutoff=14.0, binary=False)) < 1e-6
    far = torch.full((1, 1, 64), -30.0)
    far[..., 63] = 30.0
    assert float(bl.contact_map_loss(far, cutoff=14.0, binary=True)) > 10


def test_pae_loss_is_the_symmetrised_mean_over_the_block():
    pae = torch.arange(16, dtype=torch.float64).reshape(4, 4)
    mask = torch.tensor([0.0, 0, 1, 1], dtype=torch.float64)
    p = (pae + pae.T) / 2 / 31.0
    assert float(bl.pae_loss(pae, mask_1d=mask)) == pytest.approx(float(p[2:].mean()))
    assert float(bl.pae_loss(pae, mask_1d=mask, mask_1b=1 - mask)) == pytest.approx(
        float(p[2:, :2].mean())
    )


def test_helix_loss_is_the_third_diagonal_of_the_binder_block():
    n, binder = 6, 4
    logits = torch.randn(n, n, 64, dtype=torch.float64)
    offset = bl.offset_from_residue_index(torch.arange(n, dtype=torch.float64))
    block = bl.binder_block_mask(n - binder, binder, dtype=torch.float64)
    x = bl.contact_map_loss(logits, cutoff=6.0, binary=True)
    # of the three pairs three apart, two reach out of the binder block and the
    # remaining one is row 5 against column 2
    assert float(bl.helix_loss(logits, offset, block)) == pytest.approx(float(x[5, 2]))


def test_radius_of_gyration_hinge():
    ca = torch.zeros(10, 3, dtype=torch.float64)
    assert float(bl.radius_of_gyration_loss(ca)) == pytest.approx(
        math.exp(1e-4 - 2.38 * 10**0.365) - 1, abs=1e-6
    )


def test_loss_spec_from_bindcraft_settings():
    spec = bc.spec_from_settings(DEFAULT_4STAGE)
    assert spec.weights == {
        "seq_ent": 0.0,
        "exp_res": 0.0,
        "plddt": 0.1,
        "pae": 0.4,
        "i_pae": 0.1,
        "con": 1.0,
        "i_con": 1.0,
        "helix": -0.3,
        "rg": 0.3,
        "i_ptm": 0.05,
    }
    assert spec.con == bl.ContactSpec(num=2, cutoff=14.0, binary=False, seqsep=9)
    assert spec.i_con == bl.ContactSpec(num=2, cutoff=20.0, binary=False, seqsep=None)


# --------------------------------------------------------------------------------
# the parameterisation and the schedule
# --------------------------------------------------------------------------------
def test_soft_sequence_limits():
    params = torch.randn(5, 20, dtype=torch.float64)
    bias = hl.sequence_bias(5, dtype=torch.float64)  # BindCraft's spec omits C
    logits = params * 2.0 + bias
    seq = hl.soft_sequence(params, bias, soft=0.0, hard=0.0)
    assert torch.equal(seq["pseudo"], params)  # the "logits" stage sees the parameters
    seq = hl.soft_sequence(params, bias, soft=1.0, temp=0.5)
    assert torch.allclose(seq["pseudo"], F.softmax(logits / 0.5, dim=-1))
    seq = hl.soft_sequence(params, bias, soft=1.0, hard=1.0, temp=1e-2)
    assert torch.equal(seq["pseudo"], F.one_hot(logits.argmax(-1), 20).double())
    assert seq["pseudo"][:, bc.AA_ALPHABET.index("C")].sum() == 0


def test_soft_sequence_straight_through_estimator():
    params = torch.randn(5, 20, dtype=torch.float64, requires_grad=True)
    seq = hl.soft_sequence(params, temp=0.5, soft=1.0, hard=1.0)
    (hard_grad,) = torch.autograd.grad(seq["pseudo"].square().sum(), params)
    params2 = params.detach().clone().requires_grad_(requires_grad=True)
    seq2 = hl.soft_sequence(params2, temp=0.5, soft=1.0, hard=1.0)
    (soft_grad,) = torch.autograd.grad(
        (seq2["hard"].detach() * seq2["soft"]).sum() * 2, params2
    )
    assert torch.allclose(hard_grad, soft_grad)


def test_norm_seq_grad_rescales_to_sqrt_of_the_live_positions():
    grad = torch.randn(7, 20, dtype=torch.float64)
    grad[3] = 0
    out = hl.norm_seq_grad(grad)
    assert float(out.norm()) == pytest.approx(math.sqrt(6), rel=1e-6)
    direction = F.normalize(out.flatten(), dim=0)
    assert torch.allclose(direction, F.normalize(grad.flatten(), dim=0))


def test_four_stage_schedule_is_bindcrafts():
    stages = bc.four_stage_schedule(DEFAULT_4STAGE, 100)
    assert [(s.name, s.iters) for s in stages] == [
        ("logits_test", 50),
        ("logits", 25),
        ("soft", 45),
        ("hard", 5),
        ("greedy", 15),
    ]
    assert stages[-1].tries == 1
    steps = list(hl.stage_trajectory(stages))
    assert len(steps) == 140
    # the values the JAX trajectory logged at these steps
    assert steps[0][1].soft == pytest.approx(0.018, abs=5e-4)
    assert steps[49][1].soft == pytest.approx(0.9)
    assert steps[50][1].soft == pytest.approx(0.04)
    assert steps[74][1].soft == pytest.approx(1.0)
    assert steps[75][1].temp == pytest.approx(0.9565, abs=5e-5)
    assert steps[100][1].temp == pytest.approx(0.1865, abs=5e-5)
    assert steps[119][1].temp == pytest.approx(0.01)
    assert steps[120][1].hard == pytest.approx(1.0)
    assert steps[124][1].temp == pytest.approx(0.01)
    # the learning rate decays with soft and temp
    assert steps[0][1].lr_scale == pytest.approx(1.0)
    assert steps[119][1].lr_scale == pytest.approx(0.01)


def test_greedy_tries_scale_with_the_binder_length():
    stages = bc.four_stage_schedule({**DEFAULT_4STAGE, "greedy_percentage": 5}, 100)
    assert stages[-1].tries == 5


# --------------------------------------------------------------------------------
# the loop, against a stub whose output is a fixed function of the sequence
# --------------------------------------------------------------------------------
class StubAF2:
    """An AF2 stand-in: every output is a smooth, fixed function of the sequence."""

    def __init__(
        self,
        n: int,
        *,
        seed: int = 0,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        g = torch.Generator().manual_seed(seed)
        self.kw = {"device": device, "dtype": dtype}
        self.proj = (torch.randn(20, 8, generator=g, dtype=dtype) / 4).to(device)
        self.bins = torch.linspace(-2, 2, 64, **self.kw)
        self.n = n
        self.calls = 0

    def __call__(self, feats, *, soft_sequence, num_recycles=1) -> StubOutput:
        self.calls += 1
        h = torch.tanh(soft_sequence @ self.proj)
        pair = h @ h.transpose(0, 1)
        dgram = pair[..., None] * self.bins + torch.linspace(2, -2, 64, **self.kw)
        pos = torch.zeros(self.n, 37, 3, **self.kw)
        coords = torch.stack([h[:, 0] * 10, h[:, 1] * 10, h[:, 2] * 10], dim=-1)
        pos = pos + coords[:, None, :] + torch.arange(37, **self.kw)[None, :, None]
        return StubOutput(
            positions=pos,
            atom_mask=torch.ones(self.n, 37, **self.kw),
            plddt=torch.sigmoid(h.sum(-1)),
            pae=30 * torch.sigmoid(-pair),
            ptm=torch.sigmoid(pair.mean()),
            iptm=torch.sigmoid(pair.mean() - 1),
            distogram_logits=dgram,
            aligned_error_logits=torch.zeros(self.n, self.n, 64, **self.kw),
            single=h,
            pair=pair[..., None],
        )


def make_loop(
    settings,
    *,
    target_len=6,
    binder_len=5,
    seed=0,
    device=None,
    dtype=torch.float64,
    **spec_fields: object,
):
    n = target_len + binder_len
    spec = bc.spec_from_settings(settings)
    if spec_fields:
        spec = dataclasses.replace(spec, **spec_fields)
    model = StubAF2(n, device=device, dtype=dtype)
    chosen: list[list[int]] = []
    loop = hl.Hallucination(
        model,
        {},
        target_aatype=torch.arange(target_len, device=device) % 20,
        binder_len=binder_len,
        spec=spec,
        hotspot=torch.tensor([1, 2], device=device),
        seed=seed,
        device=device,
        dtype=dtype,
        select_models=chosen.append,
    )
    return loop, model, chosen


def test_the_loop_follows_the_schedule_step_for_step():
    settings = {
        **DEFAULT_4STAGE,
        "soft_iterations": 54,
        "temporary_iterations": 4,
        "hard_iterations": 2,
        "greedy_iterations": 3,
    }
    loop, model, chosen = make_loop(settings)
    stages = bc.four_stage_schedule(settings, loop.binder_len)
    trajectory = loop.run(stages, gate=-1.0)
    schedule = list(hl.stage_trajectory(stages))

    assert len(trajectory.log) == len(schedule) == 50 + 4 + 4 + 2 + 3
    for row, (name, values) in zip(trajectory.log, schedule, strict=True):
        assert row.stage == name
        if name != "greedy":
            assert row.soft == pytest.approx(values.soft)
            assert row.temp == pytest.approx(values.temp)
            assert row.hard == pytest.approx(values.hard)
    # one forward a step, plus the greedy stage's extra prediction per try and the
    # one it starts from
    assert model.calls == 60 + 1 + 3
    assert len(chosen) == model.calls
    assert all(len(m) == 1 for m in chosen)
    # the gradient stages descend
    assert trajectory.log[53].loss < trajectory.log[0].loss
    assert len(trajectory.sequence) == loop.binder_len
    assert "C" not in trajectory.sequence


def test_the_loop_stops_at_the_plddt_gate():
    settings = {
        **DEFAULT_4STAGE,
        "soft_iterations": 51,
        "temporary_iterations": 1,
        "hard_iterations": 1,
        "greedy_iterations": 1,
    }
    loop, _, _ = make_loop(settings)
    stages = bc.four_stage_schedule(settings, loop.binder_len)
    trajectory = loop.run(stages, gate=2.0)  # no trajectory can pass this
    assert len(trajectory.log) == 50
    assert trajectory.failures[0] == "Trajectory_logits_pLDDT"
    assert trajectory.stage_plddt["logits_test"] == loop.best_plddt()


def test_the_loop_keeps_the_best_step_and_clears_it_between_stages():
    settings = {
        **DEFAULT_4STAGE,
        "soft_iterations": 52,
        "temporary_iterations": 2,
        "hard_iterations": 0,
        "greedy_iterations": 0,
    }
    loop, _, _ = make_loop(settings)
    stages = bc.four_stage_schedule(settings, loop.binder_len)
    loop.run(stages, gate=-1.0)
    # after the last stage the best is the best of that stage only
    last = [r for r in loop.log if r.stage == "soft"]
    assert loop.best["loss"] == pytest.approx(min(r.loss for r in last))
    assert loop.best["loss"] > min(r.loss for r in loop.log) - 1e-9


def test_termination_reasons():
    n = 8
    pos = torch.zeros(n, 37, 3, dtype=torch.float64)
    pos += torch.arange(n, dtype=torch.float64)[:, None, None] * 20
    assert bc.ca_clash_count(pos, target_len=4) == 0
    pos[5] = pos[0]  # a binder residue on top of a target residue
    assert bc.ca_clash_count(pos, target_len=4) == 1
    neighbours = torch.zeros(n, 37, 3, dtype=torch.float64)
    assert bc.ca_clash_count(neighbours, target_len=4) == n * (n - 1) // 2 - (n - 2)


def test_interface_residues():
    n, target = 8, 4
    pos = torch.zeros(n, 37, 3, dtype=torch.float64)
    pos += torch.arange(n, dtype=torch.float64)[:, None, None] * 20
    mask = torch.ones(n, 37, dtype=torch.float64)
    assert bc.interface_residues(pos, mask, target_len=target).numel() == 0
    pos[4] = pos[3] + 1.0
    pos[6] = pos[1] + 1.0
    found = bc.interface_residues(pos, mask, target_len=target)
    assert found.tolist() == [0, 2]


def test_mutation_only_moves_one_position_and_avoids_the_omitted_amino_acid():
    loop, _, _ = make_loop(DEFAULT_4STAGE, binder_len=12)
    np.random.seed(0)
    index = np.zeros(12, dtype=int)
    plddt = np.linspace(0.1, 0.9, 12)
    for _ in range(20):
        out = loop.mutate(index, plddt)
        assert (out != index).sum() <= 1
        assert bc.AA_ALPHABET.index("C") not in out.tolist()
        index = out


def test_a_row_holds_the_numbers_reading_each_tensor_on_its_own_would_give():
    """``record`` reads a step's scalars in one transfer; the floats must not move."""
    loop, _, _ = make_loop(DEFAULT_4STAGE)
    stage = loop.spec.stages[0]
    values = stage.values(0)
    seq = hl.soft_sequence(loop.params, loop.bias, alpha=loop.alpha, temp=values.temp)
    out = loop.model({}, soft_sequence=loop.full_sequence(seq["pseudo"]))
    losses = loop.losses(out, seq, values.temp)
    total = bl.weighted_total(losses, loop.spec.weights)
    row = loop.record(stage, values, out, losses=losses, total=total, models=[0])
    assert row.loss == float(total)
    assert row.losses == {k: float(v) for k, v in losses.items()}
    assert row.plddt == 1 - float(losses["plddt"])
    assert row.ptm == float(out.ptm)
    assert row.i_ptm == float(out.iptm)


def test_scalars_that_cannot_be_stacked_are_read_one_at_a_time():
    mixed = [torch.tensor(1.5), torch.tensor(2.5, dtype=torch.float64)]
    assert hl._read_scalars(mixed) == [1.5, 2.5]
    assert hl._read_scalars([]) == []
    same = [torch.tensor(1.5), torch.tensor(2.5)]
    assert hl._read_scalars(same) == [1.5, 2.5]


def test_the_bin_values_are_built_once_per_device_and_dtype():
    """The bins never change, so a step gets the same tensor rather than a new one."""
    bins = ro.DistogramBins(bins=8, first=2.0, last=22.0, kind="midpoints", above=27.0)
    first = bins.values(dtype=torch.float64)
    assert bins.values(dtype=torch.float64) is first
    assert bins.values(dtype=torch.float32) is not first
    fresh = ro.DistogramBins(bins=8, first=2.0, last=22.0, kind="midpoints", above=27.0)
    assert torch.equal(fresh.values(dtype=torch.float64), first)
    assert fresh == bins  # the cache is not part of what the record is


def test_an_extra_gradient_term_is_normalised_on_its_own_and_added():
    """ef2inv's rule: norm(structure) + w * norm(plm), not norm(structure + w * plm)."""
    loop, _, _ = make_loop(DEFAULT_4STAGE)
    stage, values = loop.spec.stages[0], loop.spec.stages[0].values(0)
    before = loop.params.detach().clone()
    plain = loop.gradient_step(stage, values)
    plain_update = (before - loop.params.detach()) / (
        loop.learning_rate * values.lr_scale
    )

    extra = torch.zeros_like(before)
    extra[0, 0] = 1.0
    loop.params = before.clone()
    loop.extra_gradients = lambda _loop, _params, _values: [(0.25, extra)]
    loop.gradient_step(stage, values)
    with_extra = (before - loop.params.detach()) / (
        loop.learning_rate * values.lr_scale
    )

    want = plain_update + 0.25 * hl.norm_seq_grad(extra)
    assert torch.allclose(with_extra, want, atol=1e-10)
    assert plain.loss == loop.log[0].loss


def test_the_loop_builds_a_terms_own_sequence_from_the_parameters():
    """An extra-gradient term runs after the fold's graph is gone, so it rebuilds."""
    loop, _, _ = make_loop(DEFAULT_4STAGE)
    values = loop.spec.stages[0].values(0)
    params = loop.params.detach().requires_grad_(requires_grad=True)
    seq = loop.sequence(params, values)
    direct = hl.soft_sequence(
        params,
        loop.bias,
        alpha=loop.alpha,
        temp=values.temp,
        soft=values.soft,
        hard=values.hard,
    )
    for key, value in direct.items():
        assert torch.equal(seq[key], value)


def test_a_ramped_option_may_be_a_tensor_so_a_captured_step_can_change_it():
    """``soft``, ``temp`` and ``hard`` as zero-dimensional tensors give the same
    sequence as the floats, which is what lets a CUDA graph replay the step: a graph
    cannot re-read a Python float, and a step whose options are device scalars needs
    no second parameterisation written for it."""
    loop, _, _ = make_loop(DEFAULT_4STAGE)
    values = loop.spec.stages[1].values(3)
    params = loop.params.detach().requires_grad_(requires_grad=True)
    floats = loop.sequence(params, values)
    as_tensors = hl.soft_sequence(
        params,
        loop.bias,
        alpha=loop.alpha,
        **{
            name: torch.tensor(getattr(values, name), dtype=params.dtype)
            for name in ("temp", "soft", "hard")
        },
    )
    assert values.soft not in (0.0, 1.0)  # a ramp, not a corner
    for key, value in floats.items():
        assert torch.allclose(as_tensors[key], value, atol=1e-7)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="a CUDA graph needs a CUDA device"
)
def test_a_whole_step_captures_and_replays_the_descent_it_captured():
    """The real thing, on a device: capture a step and run a stage through the graph,
    against the same stage run eagerly from the same seed.

    Replay is not meant to be bit-identical -- it is the same kernels on the same
    numbers, so it is -- but what this asserts is the property that matters: after
    three replays the parameters and the logged losses are the eager trajectory's, and
    the row of each step is filed against the sequence that step folded."""
    kw = {"device": torch.device("cuda"), "dtype": torch.float32}
    eager, _, _ = make_loop(DEFAULT_4STAGE, sample_models=False, **kw)
    graphed, _, _ = make_loop(DEFAULT_4STAGE, sample_models=False, **kw)
    stage = eager.spec.stages[0]
    assert torch.equal(eager.params, graphed.params)

    captured = graphed.capture(stage, stage.values(0))
    try:
        assert (tuple(graphed.params.shape), False) in graphed.graphs
        for i in range(3):
            eager.gradient_step(stage, stage.values(i))
            graphed.gradient_step(stage, stage.values(i))
        assert graphed.log[0].loss == pytest.approx(eager.log[0].loss, rel=1e-5)
        assert graphed.log[-1].loss == pytest.approx(eager.log[-1].loss, rel=1e-5)
        assert torch.allclose(graphed.params, eager.params, atol=1e-5)
        assert torch.allclose(graphed.best["params"], eager.best["params"], atol=1e-5)
    finally:
        captured.close()


def test_a_run_that_draws_its_model_each_step_refuses_to_be_captured():
    """BindCraft folds one of AlphaFold's five per step. A graph decides on the host
    once, so a captured trajectory would fold the same one a hundred and fifty times:
    the capture says so instead of quietly doing it."""
    loop, _, _ = make_loop(DEFAULT_4STAGE)
    assert loop.sample_models
    assert loop.num_models < loop.model_count
    stage = loop.spec.stages[0]
    with pytest.raises(ValueError, match="sample_models"):
        loop.capture(stage, stage.values(0))
    loop.sample_models = False
    assert loop.graphs == {}


def test_a_row_can_be_filed_against_the_parameters_its_loss_came_from():
    """A captured step updates the parameters in place, so by the time its row is
    built ``loop.params`` is the *next* step's; the row takes the copy the capture
    kept instead, and the best-so-far a trajectory returns is that one."""
    loop, _, _ = make_loop(DEFAULT_4STAGE)
    stage = loop.spec.stages[0]
    values = stage.values(0)
    before = loop.params.detach().clone()
    loop.params = loop.params + 1.0  # what an in-place update would have left behind
    output = ro.Prediction(distogram_logits=torch.zeros(11, 11, 64))
    losses = {"con": torch.tensor(0.5)}
    row = loop.record(
        stage,
        values,
        output,
        losses=losses,
        total=torch.tensor(0.5),
        models=[0],
        params=before,
    )
    assert row.loss == pytest.approx(0.5)
    assert torch.equal(loop.best["params"], before)


def test_the_captured_step_is_kept_by_shape_and_the_step_uses_it():
    """``capture`` files a step by the parameters' shape and ``gradient_step`` replays
    whatever is filed there, so a stage runs through either road unchanged. Captured
    here by a stand-in -- the capture itself needs a device -- because what is being
    tested is the loop's side of it: that a step defers to the graph for its shape."""
    loop, _, _ = make_loop(DEFAULT_4STAGE)
    stage = loop.spec.stages[0]
    rows = []

    class _Captured:
        def step(self, stage, values, *, defer=False) -> str:
            rows.append((stage.name, values.soft))
            return "replayed"

    loop.graphs[(tuple(loop.params.shape), False)] = _Captured()
    assert loop.gradient_step(stage, stage.values(0)) == "replayed"
    assert rows == [(stage.name, stage.values(0).soft)]
    loop.graphs.clear()
    assert isinstance(loop.gradient_step(stage, stage.values(0)), hl.StepRecord)


def test_the_hallucinate_command_prints_each_models_procedure():
    pytest.importorskip("rich_click")
    from click.testing import CliRunner

    from foldjet.design.commands import design

    runner = CliRunner()
    for model, steps in (("bindcraft", 140), ("boltzdesign1", 157), ("ef2inv", 150)):
        result = runner.invoke(design, ["hallucinate", model, "--json"])
        assert result.exit_code == 0, result.output
        procedure = json.loads(result.output)
        assert procedure["model"] == model
        assert procedure["steps"] == steps
        assert procedure["stages"], model
        assert procedure["losses"]
    plain = runner.invoke(design, ["hallucinate", "ef2inv"])
    assert plain.exit_code == 0
    assert "anneal" in plain.output
    unknown = runner.invoke(design, ["hallucinate", "nope"])
    assert unknown.exit_code != 0


def test_the_hallucinate_command_reads_bindcrafts_own_settings():
    pytest.importorskip("rich_click")
    from click.testing import CliRunner

    from foldjet.design.commands import design

    with CliRunner().isolated_filesystem():
        Path("settings.json").write_text(json.dumps(DEFAULT_4STAGE))
        result = CliRunner().invoke(
            design,
            ["hallucinate", "bindcraft", "--settings", "settings.json", "--json"],
        )
        assert result.exit_code == 0, result.output
        procedure = json.loads(result.output)
        assert procedure["steps"] == 140
        assert procedure["losses"]["helix"] == DEFAULT_4STAGE["weights_helicity"]
        wrong = CliRunner().invoke(
            design, ["hallucinate", "ef2inv", "--settings", "settings.json"]
        )
        assert wrong.exit_code != 0


def test_a_deferred_row_is_the_row_a_synchronous_one_would_be():
    """``defer`` keeps the numbers on the device and picks the best there; after
    ``flush`` the log and the best-so-far are the synchronous path's."""
    values_by_step = [0.9, 0.4, 0.7, 0.4, 0.2]
    loops = []
    for defer in (False, True):
        loop, _, _ = make_loop(DEFAULT_4STAGE)
        stage = loop.spec.stages[0]
        for i, value in enumerate(values_by_step):
            loop.params = torch.full_like(loop.params, float(i))
            output = ro.Prediction(distogram_logits=torch.zeros(11, 11, 64))
            loop.record(
                stage,
                stage.values(i),
                output,
                losses={"con": torch.tensor(value), "plddt": torch.tensor(0.25)},
                total=torch.tensor(value),
                models=[0],
                defer=defer,
            )
            loop.step_index += 1
        loop.flush()
        loops.append(loop)
    eager, deferred = loops
    assert [r.loss for r in deferred.log] == pytest.approx([r.loss for r in eager.log])
    assert [r.plddt for r in deferred.log] == pytest.approx([0.75] * 5)
    assert float(deferred.best["loss"]) == pytest.approx(0.2)
    assert torch.equal(deferred.best["params"], eager.best["params"])
    assert int(deferred.best["step"]) == eager.best["step"] == 4


def test_a_restart_gives_the_next_design_the_first_ones_start_in_the_same_buffer():
    """``restart`` redraws what is a design's own and writes the parameters in place,
    so a captured step's buffer (and the graph over it) survives into the next design."""
    loop, _, _ = make_loop(DEFAULT_4STAGE, seed=7)
    start = loop.params.clone()
    buffer = loop.params
    stage = loop.spec.stages[0]
    for i in range(3):
        loop.gradient_step(stage, stage.values(i))
    assert loop.log
    loop.params = buffer  # what a capture holds: one buffer written in place
    loop.restart(7)
    assert loop.params is buffer
    assert torch.equal(loop.params, start)
    assert loop.log == [] and loop.best == {} and loop.step_index == 0
    loop.restart(8)
    assert not torch.equal(loop.params, start)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="a CUDA graph needs a CUDA device"
)
def test_a_captured_step_replays_under_the_parameter_set_drawn_each_step():
    """``swap_models``: ``select_models`` copies the drawn set into the live storage,
    the graph reads that storage, so the replay folds the draw and not the capture's."""
    kw = {"device": torch.device("cuda"), "dtype": torch.float32}
    fields = {"model_count": 2, "num_models": 1, "sample_models": True}
    eager, e_model, _ = make_loop(DEFAULT_4STAGE, **fields, **kw)
    graphed, g_model, _ = make_loop(DEFAULT_4STAGE, **fields, **kw)
    sets = [e_model.proj.clone(), (e_model.proj * -1.7 + 0.3).clone()]
    for loop, model in ((eager, e_model), (graphed, g_model)):
        def select(models, model=model):
            model.proj.copy_(sets[models[0]])
        loop.select_models = select
        loop.swap_models = True
    stage = eager.spec.stages[0]
    captured = graphed.capture(stage, stage.values(0))
    try:
        graphed.rng.set_state(eager.rng.get_state())  # the capture's own draws
        drawn = []
        for i in range(6):
            eager.gradient_step(stage, stage.values(i))
            graphed.gradient_step(stage, stage.values(i))
            drawn.append(graphed.log[-1].models)
        assert {m[0] for m in drawn} == {0, 1}, "the draw must reach both sets"
        assert [r.models for r in graphed.log] == [r.models for r in eager.log]
        assert [r.loss for r in graphed.log] == pytest.approx(
            [r.loss for r in eager.log], rel=1e-4
        )
    finally:
        captured.close()
