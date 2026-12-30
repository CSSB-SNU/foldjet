"""Mosaic on the shared hallucination loop: the simplex-APGM optimiser and the four distogram terms.

Every reference here is the float64 NumPy transcription of ``mosaic.optimizers`` /
``mosaic.losses.structure_prediction`` (escalante-bio/mosaic, MIT), so the comparison is
rms/max against float64, not against another torch path. Mosaic puts the binder FIRST in
the token order and FoldJet puts it LAST; the reference is evaluated binder-first and the
FoldJet side on the same logits permuted binder-last, which is the check that the two
orders agree. CPU only.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from foldjet.models.design.hallucination import optimiser
from foldjet.models.design.hallucination.loop import Hallucination
from foldjet.models.design.hallucination.losses import (
    Layout,
    binder_losses,
    offset_from_residue_index,
)
from foldjet.models.design.hallucination.spec import MODELS, MOSAIC, spec_for
from foldjet.models.design.shared.readout import MOSAIC_BOLTZ2_BINS, Prediction

BINS = np.linspace(2.0, 22.0, 64)


# ---------------------------------------------------------------- float64 references (Mosaic)
def np_projection_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """``mosaic.optimizers.projection_simplex``, verbatim."""
    v = np.array(v, dtype=np.float64)
    n_features = v.shape[1]
    u = np.sort(v, axis=1)[:, ::-1]
    zz = np.ones(len(v)) * z
    cssv = np.cumsum(u, axis=1) - zz[:, np.newaxis]
    ind = np.arange(n_features) + 1
    cond = u - cssv / ind > 0
    rho = np.count_nonzero(cond, axis=1)
    theta = cssv[np.arange(len(v)), rho - 1] / rho
    return np.maximum(v - theta[:, np.newaxis], 0)


def np_log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def np_contact_cross_entropy(logits: np.ndarray, cutoff: float) -> np.ndarray:
    """``contact_cross_entropy``: ``sum(px_ * log_softmax)`` with ``px_`` renormalised below the cutoff."""
    log_p = np_log_softmax(logits)
    mask = cutoff > BINS
    shifted = np.where(mask, log_p, -np.inf)
    px = np.exp(shifted - shifted.max(-1, keepdims=True))
    px = px / px.sum(-1, keepdims=True)
    return (np.where(mask, px, 0.0) * log_p).sum(-1)


def np_within_binder_contact(logits: np.ndarray, binder: int) -> float:
    """``WithinBinderContact`` (sep > 8, 25 contacts, 14 A); binder-first logits."""
    block = np_contact_cross_entropy(logits[:binder, :binder], 14.0)
    index = np.arange(binder)
    allowed = np.abs(index[:, None] - index[None, :]) > 8
    top = np.sort(block + (1 - allowed) * -30, axis=-1)[:, ::-1][:, :25]
    return -float(top.mean(-1).mean())


def np_binder_target_contact(
    logits: np.ndarray, binder: int, epitope: list[int] | None
) -> float:
    """``BinderTargetContact`` (top-3 over target columns, 20 A)."""
    block = np_contact_cross_entropy(logits[:binder, binder:], 20.0)
    if epitope is not None:
        block = block[:, epitope]
    top = np.sort(block, axis=-1)[:, ::-1][:, :3]
    return -float(top.mean(-1).mean())


def np_helix(logits: np.ndarray, binder: int) -> float:
    """``HelixLoss``: ``elu(-2 - mean diag3 log P(d < 6))``."""
    log_p = np_log_softmax(logits[:binder, :binder])
    mask = BINS < 6.0
    from scipy.special import logsumexp

    log_contact = logsumexp(log_p[..., mask], axis=-1)
    value = np.diagonal(log_contact, 3).mean()
    x = -2.0 - value
    return float(x if x > 0 else np.expm1(x))


def np_radius_of_gyration(
    logits: np.ndarray, binder: int, target: float | None
) -> float:
    """``DistogramRadiusOfGyration``: the whole-matrix mean with a zero diagonal."""
    p = np.exp(np_log_softmax(logits[:binder, :binder]))
    squared = (p * BINS**2).sum(-1)
    np.fill_diagonal(squared, 0)
    rg = np.sqrt(squared.mean() + 1e-8)
    th = 2.38 * binder**0.365 if target is None else target
    x = rg - th
    return float(x if x > 0 else np.expm1(x))


def binder_last(logits: np.ndarray, binder: int) -> np.ndarray:
    """Move the first ``binder`` tokens of both pair axes behind the target's."""
    order = np.concatenate([np.arange(binder, logits.shape[0]), np.arange(binder)])
    return logits[np.ix_(order, order)]


@pytest.fixture(scope="module")
def logits_first() -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(0)
    binder, target = 44, 31
    raw = 2.0 * rng.normal(size=(binder + target, binder + target, 64))
    return 0.5 * (raw + raw.transpose(1, 0, 2)), binder


def layout_for(total: int, binder: int, hotspot=None) -> Layout:
    target = total - binder
    index = torch.cat([torch.arange(target), target - 1 + 50 + torch.arange(binder)])
    return Layout(
        target_len=target,
        binder_len=binder,
        offset=offset_from_residue_index(index),
        hotspot=hotspot,
    )


def our_terms(
    logits_first: np.ndarray, binder: int, spec=MOSAIC, hotspot=None
) -> dict[str, float]:
    logits = torch.as_tensor(binder_last(logits_first, binder), dtype=torch.float64)
    prediction = Prediction(distogram_logits=logits)
    layout = layout_for(logits.shape[0], binder, hotspot)
    return {k: float(v) for k, v in binder_losses(prediction, spec, layout).items()}


# ---------------------------------------------------------------- the terms
def test_spec_row_is_mosaics_readme_objective() -> None:
    row = spec_for("mosaic")
    assert "mosaic" in MODELS and row is MOSAIC
    assert (
        row.optimiser == "simplex_apgm"
        and row.momentum == 0.9
        and row.learning_rate == 0.1
    )
    assert dict(row.weights) == {"i_con": 4.0, "rg": 1.0, "con": 1.0, "helix": 0.3}
    assert row.stages[0].iters == 150 and row.width == 20 and row.omit == ""
    assert MOSAIC_BOLTZ2_BINS.values().tolist() == pytest.approx(BINS.tolist())


def test_distogram_terms_match_mosaic_in_float64(logits_first) -> None:
    logits, binder = logits_first
    ours = our_terms(logits, binder)
    assert ours["con"] == pytest.approx(
        np_within_binder_contact(logits, binder), rel=1e-9
    )
    assert ours["i_con"] == pytest.approx(
        np_binder_target_contact(logits, binder, None), rel=1e-9
    )
    assert ours["helix"] == pytest.approx(np_helix(logits, binder), rel=1e-9)
    assert ours["rg"] == pytest.approx(
        np_radius_of_gyration(logits, binder, 15.0), rel=1e-9
    )


def test_epitope_restricts_the_target_columns_not_the_rows(logits_first) -> None:
    logits, binder = logits_first
    hotspot = torch.tensor([3, 4, 9, 17, 20])
    ours = our_terms(logits, binder, hotspot=hotspot)
    reference = np_binder_target_contact(logits, binder, hotspot.tolist())
    assert ours["i_con"] == pytest.approx(reference, rel=1e-9)


def test_default_rg_target_is_the_globular_estimate(logits_first) -> None:
    from dataclasses import replace

    logits, binder = logits_first
    ours = our_terms(logits, binder, spec=replace(MOSAIC, rg_target=None))
    assert ours["rg"] == pytest.approx(
        np_radius_of_gyration(logits, binder, None), rel=1e-9
    )


# ---------------------------------------------------------------- the optimiser
def test_projection_is_mosaics_in_float64_and_close_in_float32() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(37, 20)) * rng.choice([0.05, 1.0, 20.0], size=(37, 1))
    reference = np_projection_simplex(x)
    got64 = optimiser.project_simplex(torch.as_tensor(x)).numpy()
    assert np.abs(got64 - reference).max() < 1e-12
    got32 = optimiser.project_simplex(torch.as_tensor(x, dtype=torch.float32)).numpy()
    assert np.abs(got32 - reference).max() < 2e-6 * max(1.0, np.abs(x).max())
    assert np.allclose(got64.sum(-1), 1.0) and (got64 >= 0).all()


def np_apgm_step(x, x_prev, grad_v, *, momentum, stepsize):
    """One ``simplex_APGM`` update given the gradient at ``v`` (verbatim from upstream)."""
    v = x + momentum * (x - x_prev)
    g = np.nan_to_num(grad_v - grad_v.mean(axis=-1, keepdims=True))
    n = np.sqrt((g**2).sum())
    max_norm = np.sqrt(x.shape[0])
    if n > max_norm:
        g = g * (max_norm / n)
    return np_projection_simplex(v - stepsize * g)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 50.0])  # below and above the sqrt(N) clip
def test_apgm_step_is_mosaics_in_float64(scale) -> None:
    rng = np.random.default_rng(2)
    x = np_projection_simplex(rng.normal(size=(23, 20)))
    prev = np_projection_simplex(rng.normal(size=(23, 20)))
    grad_v = scale * rng.normal(size=(23, 20))
    expected = np_apgm_step(x, prev, grad_v, momentum=0.9, stepsize=0.1)
    # the loop differentiates with respect to x, through v = x + m (x - prev): (1 + m) * grad_v
    got = optimiser.apgm_next(
        torch.as_tensor(x),
        torch.as_tensor(prev),
        torch.as_tensor(grad_v * 1.9),
        momentum=0.9,
        stepsize=0.1,
    )
    assert np.abs(got.numpy() - expected).max() < 1e-12


# ---------------------------------------------------------------- the loop
class _Stub:
    """A smooth differentiable 'predictor': distogram logits that are a function of the sequence."""

    def __init__(self, total: int) -> None:
        g = torch.Generator().manual_seed(3)
        self.a = torch.randn(20, 6, generator=g, dtype=torch.float64)
        self.b = torch.randn(6, 64, generator=g, dtype=torch.float64)
        self.c = torch.randn(total, total, 64, generator=g, dtype=torch.float64)

    def __call__(self, feats, *, soft_sequence, num_recycles=0, **_):
        z = soft_sequence.to(torch.float64) @ self.a
        pair = (z[:, None, :] * z[None, :, :]) @ self.b
        logits = pair + self.c
        return Prediction(distogram_logits=0.5 * (logits + logits.transpose(0, 1)))


def make_loop(seed: int = 0) -> Hallucination:
    target, binder = 21, 40
    stub = _Stub(target + binder)
    aatype = torch.randint(0, 20, (target,), generator=torch.Generator().manual_seed(4))
    return Hallucination(
        stub,
        {},
        spec=MOSAIC,
        target_aatype=aatype,
        binder_len=binder,
        seed=seed,
        dtype=torch.float64,
    )


def test_loop_follows_mosaics_apgm_trajectory_in_float64() -> None:
    from foldjet.models.design.hallucination.losses import weighted_total

    loop = make_loop()
    x = loop.params.clone()
    assert (
        torch.allclose(x.sum(-1), torch.ones(40, dtype=torch.float64))
        and (x >= 0).all()
    )
    stage = MOSAIC.stages[0]
    steps = 12

    # the literal Mosaic loop, the gradient taken with torch autograd at v, float64
    ref_x, ref_prev, ref_losses = x.clone(), x.clone(), []
    for _ in range(steps):
        v = (ref_x + 0.9 * (ref_x - ref_prev)).requires_grad_(True)
        out = loop.model(None, soft_sequence=loop.full_sequence(v))
        total = weighted_total(loop.losses(out, {"logits": v}, 1.0), MOSAIC.weights)
        (g,) = torch.autograd.grad(total, v)
        ref_losses.append(float(total.detach()))
        new = np_apgm_step(
            ref_x.numpy(), ref_prev.numpy(), g.numpy(), momentum=0.9, stepsize=0.1
        )
        ref_prev, ref_x = ref_x, torch.as_tensor(new)

    loop.run([stage.__class__(stage.name, steps, soft=0.0, dropout=False)])
    loop.flush()
    assert (loop.params - ref_x).abs().max() < 1e-10
    assert [r.loss for r in loop.log] == pytest.approx(ref_losses, rel=1e-10)
    assert ref_losses[-1] < ref_losses[0]


def test_restart_resets_the_extrapolation_buffer() -> None:
    loop = make_loop()
    stage = MOSAIC.stages[0]
    loop.run([stage.__class__(stage.name, 3, soft=0.0, dropout=False)])
    loop.restart(seed=7)
    assert torch.equal(loop.previous, loop.params)
    assert torch.allclose(loop.params.sum(-1), torch.ones(40, dtype=torch.float64))


def test_best_design_is_the_iterate_the_best_step_led_to() -> None:
    loop = make_loop()
    stage = MOSAIC.stages[0]
    trajectory = loop.run([stage.__class__(stage.name, 6, soft=0.0, dropout=False)])
    assert len(trajectory.sequence) == 40
    assert torch.allclose(
        loop.best["params"].sum(-1), torch.ones(40, dtype=torch.float64)
    )


# ---------------------------------------------------------------- the command
def test_runner_knows_mosaic_and_names_what_it_needs(tmp_path) -> None:
    import rich_click as click

    from foldjet.models.design.hallucination import runner

    assert "mosaic" in runner.SETUPS
    with pytest.raises(click.UsageError, match=r"boltz2.miniworld.pt"):
        runner.check(
            runner.Options(
                model="mosaic", target=tmp_path / "t.pdb", out=tmp_path / "o"
            )
        )
    runner.check(
        runner.Options(
            model="mosaic",
            target=tmp_path / "t.pdb",
            out=tmp_path / "o",
            weights=(tmp_path / "boltz2.miniworld.pt",),
        )
    )


def test_describe_prints_the_apgm_procedure(capsys) -> None:
    from foldjet.models.design.hallucination import runner

    assert (
        runner.describe(runner.Options(model="mosaic", binder_length=60), as_json=True)
        == 0
    )
    shown = capsys.readouterr().out
    assert (
        '"simplex_apgm"' in shown
        and '"momentum": 0.9' in shown
        and '"i_con": 4.0' in shown
    )


def test_the_design_cli_lists_mosaic() -> None:
    from foldjet.models.design import cli

    assert "mosaic" in cli.CAPABILITIES["hallucinate"]


# ---------------------------------------------------------------- the release (GPU, real Boltz-2 weights)
_RELEASE = ("MOSAIC_WEIGHTS", "MOSAIC_TARGET")
needs_release = pytest.mark.skipif(
    not torch.cuda.is_available() or not all(os.environ.get(k) for k in _RELEASE),
    reason="needs a GPU, the converted Boltz-2 checkpoint (MOSAIC_WEIGHTS) and a PDB with chain A (MOSAIC_TARGET)",
)


@needs_release
def test_sequence_reaches_the_trunk_and_the_graph_is_the_eager_step() -> None:
    import dataclasses
    from pathlib import Path

    from foldjet.models.design.hallucination import targets

    kw = {
        "target": Path(os.environ["MOSAIC_TARGET"]),
        "chain": "A",
        "binder_length": 40,
        "checkpoint": Path(os.environ["MOSAIC_WEIGHTS"]),
        "seed": 0,
        "device": torch.device("cuda"),
        "graph": False,
    }
    eager, graphed = targets.mosaic_setup(**kw), targets.mosaic_setup(**kw)
    loop, other = eager.loop, graphed.loop
    # the binder's residues are inputs of the trunk: two sequences, two distograms
    onehot = torch.eye(20, device="cuda")
    with torch.no_grad():
        rows_a = onehot[torch.zeros(40, dtype=torch.long)]
        rows_w = onehot[torch.full((40,), 17)]
        a = loop.model(loop.feats, soft_sequence=loop.full_sequence(rows_a))
        w = loop.model(loop.feats, soft_sequence=loop.full_sequence(rows_w))
    binder = slice(loop.target_len, loop.target_len + 40)
    assert (a.distogram_logits[binder] - w.distogram_logits[binder]).abs().mean() > 0.1
    # the captured step is the same step: same losses from the same seed
    stage = dataclasses.replace(eager.stages[0], iters=3)
    other.capture(stage, stage.values(0))
    other.restart(0)
    loop.restart(0)
    for i in range(3):
        loop.gradient_step(stage, stage.values(i))
        other.gradient_step(stage, stage.values(i))
    loop.flush()
    other.flush()
    for ours, theirs in zip(loop.log, other.log, strict=True):
        assert ours.loss == pytest.approx(theirs.loss, rel=2e-3)
