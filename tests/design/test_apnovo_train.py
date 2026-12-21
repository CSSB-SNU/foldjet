# ruff: noqa: E501, D102, D103, C408, PT018, CPY001, T201, PLC0415, FBT001, SLF001, PLR2004, PLR0913, ANN001, ANN202, ANN204, D101, D107, ERA001
"""AlphaProtein Novo training: the examples, the loss, gradients against fp64, and the captured step (the GPU tests need a CUDA card)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import torch

from foldjet.design.apnovo import train as T
from foldjet.design.apnovo import train_data as D
from foldjet.design.apnovo.sampler import MASK_TOKEN, SamplingConfig, sequence_alpha

SMALL = {"blocks": 2}
needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA card needed"
)


def small_config(**kw) -> T.TrainConfig:
    return T.TrainConfig(out="", batch=4, **{**SMALL, **kw})


def small_model(cfg: T.TrainConfig, device: str) -> T.APNovoDenoiser:
    model = T.build_model(cfg, device=device)
    # a narrower trunk keeps the CPU test quick; the width is not what the tests are about
    return model


def batch_of(cfg: T.TrainConfig, k: int = 0) -> dict[str, torch.Tensor]:
    return D.Batches(
        D.SyntheticSource(8, cfg.length, cfg.seed),
        D.DataConfig(length=cfg.length, rows=cfg.rows),
        cfg.batch,
        cfg.seed,
    ).make(k)


def test_batches_are_a_function_of_seed_and_index() -> None:
    cfg = small_config()
    a, b, c = batch_of(cfg, 3), batch_of(cfg, 3), batch_of(cfg, 4)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(a["eps"], c["eps"])
    assert a["x0"].shape == (4, 128, 37, 3) and a["unindexed_positions"].shape == (
        4,
        32,
        37,
        3,
    )


def test_noise_and_masking_follow_the_released_schedule() -> None:
    cfg = D.DataConfig()
    rng = np.random.default_rng(0)
    structure = D.synthetic_chain(rng, 128)
    ts, fractions = [], []
    for i in range(400):
        ex = D.build_example(structure, np.random.default_rng(i), cfg)
        t = float(ex["sigma"])
        assert cfg.tmin <= t <= cfg.tmax
        free = (ex["sequence_mask"] > 0) & (ex["fixed_seq_mask"] == 0)
        if free.sum():
            fractions.append((t, float(ex["masked"][free].mean())))
        # the fixed motif and the padding are never masked; masked rows show MASK_TOKEN; padding is type 0
        assert (
            not (ex["masked"] * ex["fixed_seq_mask"]).any()
            and not (ex["masked"] * (1 - ex["sequence_mask"])).any()
        )
        assert (ex["aatype_in"][ex["masked"] > 0] == MASK_TOKEN).all()
        ts.append(t)
    assert (
        abs(np.mean(np.log(ts)) - cfg.lognormal_mean) < 0.5
    )  # clipping pulls the tails in
    # the mean masked fraction at high t is ~1 and at low t ~0, tracking 1 - alpha(t)
    hi = [f for t, f in fractions if t > 30]
    lo = [f for t, f in fractions if t < 0.3]
    assert np.mean(hi) > 0.95 and np.mean(lo) < 0.1
    alpha = float(sequence_alpha(torch.tensor(5.5), SamplingConfig()))
    mid = [f for t, f in fractions if 4.5 < t < 6.5]
    assert abs(np.mean(mid) - (1 - alpha)) < 0.15


def test_unindexed_motif_is_taken_out_of_the_indexed_rows() -> None:
    cfg = D.DataConfig(p_no_motif=0.0, p_unindexed=1.0)
    ex = D.build_example(
        D.synthetic_chain(np.random.default_rng(1), 100), np.random.default_rng(2), cfg
    )
    assert ex["fixed_atom_mask"].sum() == 0 and ex["fixed_seq_mask"].sum() == 0
    assert ex["unindexed_aatype_mask"].sum() > 0 and ex["unindexed_atom_mask"].sum() > 0
    ex = D.build_example(
        D.synthetic_chain(np.random.default_rng(1), 100),
        np.random.default_rng(2),
        D.DataConfig(p_no_motif=0.0, p_unindexed=0.0),
    )
    assert ex["fixed_seq_mask"].sum() > 0 and ex["unindexed_aatype_mask"].sum() == 0
    assert np.allclose(
        ex["crop_cond_positions"], ex["x0"] * ex["fixed_atom_mask"][..., None]
    )


def test_schedules() -> None:
    cfg = small_config(warmup=10, lr=1e-3)
    assert T.learning_rate(5, cfg) == pytest.approx(5e-4) and T.learning_rate(
        50, cfg
    ) == pytest.approx(1e-3)
    assert T.ema_weight(0, 0.999) == pytest.approx(0.9) and T.ema_weight(
        10**6, 0.999
    ) == pytest.approx(0.001)


def test_loss_is_finite_and_every_parameter_gets_a_gradient() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = small_config()
    model = small_model(cfg, dev)
    with (
        torch.no_grad()
    ):  # the zero-initialised heads would hide the gradient of the trunk
        for name in (
            "f_theta",
            "skip",
            "aatype_head",
            "motif_head",
            "coords_unc",
            "seq_unc",
        ):
            getattr(model, name).weights.normal_(0, 0.05)
    batch = {k: v.to(dev) for k, v in batch_of(cfg).items() if k != "self_cond"}
    loss, stats = T.forward_loss(model, batch, cfg, self_cond=True)
    loss.backward()
    assert math.isfinite(float(loss)) and torch.isfinite(stats).all()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert (
        model.transformer.blocks[0]
        .CrossAttention_0.q_projection.weights.grad.abs()
        .sum()
        > 0
    )  # the motif cross-attention is trained


@needs_cuda
def test_gradients_against_fp64() -> None:
    cfg = small_config()
    batch = {k: v.cuda() for k, v in batch_of(cfg).items() if k != "self_cond"}
    ref = T.build_model(cfg, device="cuda")
    with torch.no_grad():
        for name in (
            "f_theta",
            "skip",
            "aatype_head",
            "motif_head",
            "coords_unc",
            "seq_unc",
        ):
            getattr(ref, name).weights.normal_(0, 0.05)
    state = {k: v.clone() for k, v in ref.state_dict().items()}
    ref64 = T.build_model(cfg, device="cuda").double()
    ref64.load_state_dict({k: v.double() for k, v in state.items()})
    for m in ref64.modules():
        if hasattr(m, "tf32"):
            m.tf32 = False
    b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in batch.items()}
    l64, _ = T.forward_loss(ref64, b64, cfg, self_cond=True)
    l64.backward()
    g64 = {n: p.grad.clone() for n, p in ref64.named_parameters()}
    norm = torch.sqrt(sum((g**2).sum() for g in g64.values()))
    # (TF32 everywhere, F.layer_norm): the training default; (no TF32): only the layer-norm formula and the summation order differ from the reference
    for tf32, tolerance in ((False, 1e-4), (True, 3e-2)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        model = T.build_model(cfg, device="cuda")
        model.load_state_dict(state)
        for m in model.modules():
            if hasattr(m, "tf32"):
                m.tf32 = tf32
        loss, _ = T.forward_loss(model, batch, cfg, self_cond=True)
        loss.backward()
        err = torch.sqrt(
            sum(
                ((p.grad.double() - g64[n]) ** 2).sum()
                for n, p in model.named_parameters()
            )
        )
        assert abs(float(loss) - float(l64)) / abs(float(l64)) < 5e-3
        assert float(err / norm) < tolerance, (tf32, float(err / norm))
    torch.backends.cuda.matmul.allow_tf32 = False


@needs_cuda
def test_captured_step_equals_the_eager_step_and_loss_goes_down() -> None:
    cfg = small_config(steps=1, warmup=1, lr=1e-3, graph=True)
    batches = [batch_of(cfg, k) for k in range(2)]
    for b in batches:
        b["self_cond"] = torch.tensor(1.0)
    eager_cfg = dataclasses.replace(cfg, graph=False)
    graph_model, eager_model = T.build_model(cfg), T.build_model(eager_cfg)
    stepper, eager = T.Stepper(graph_model, cfg), T.Stepper(eager_model, eager_cfg)
    stepper.precapture(batches[0])
    for b in batches:
        stepper(b)
        eager(b)
    torch.cuda.synchronize()
    for (n, a), (_, e) in zip(
        graph_model.named_parameters(), eager_model.named_parameters(), strict=True
    ):
        assert torch.allclose(a, e, rtol=1e-3, atol=1e-5), n
    # the same batch repeated: the loss falls
    cfg2 = small_config(lr=3e-4, warmup=1)
    model = T.build_model(cfg2)
    s = T.Stepper(model, cfg2)
    b = batch_of(cfg2)
    b["self_cond"] = torch.tensor(0.0)
    s.precapture(b)
    first = None
    for _ in range(40):
        s(b)
        if first is None:
            torch.cuda.synchronize()
            first = float(s.window[0])
            s.window.zero_()
    torch.cuda.synchronize()
    last = float(s.window[0]) / 39
    assert math.isfinite(last) and last < first
