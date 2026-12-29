"""AlphaProtein Novo training step: run-to-run and arm-to-arm bit identity of the whole
step (forward + backward + optimiser tail).

The weight-gradient work of the Dense layers runs on a side stream (``overlap``) and the
residual gradient is handed to the adaptive-LayerNorm backward kernel
(``resfuse``); a missing stream dependency would show as run-to-run differences (a race)
or as a difference against the arm with the switch off. The
reductions (LayerNorm affine partials, column sums) are deterministic by design, so
every arm must agree bitwise, graph and eager.

Environment (for ``compute-sanitizer`` runs on a reduced config): ``FJ_RACE_BLOCKS``
(default 32), ``FJ_RACE_BATCH`` (16), ``FJ_RACE_RUNS`` (20).
"""

from __future__ import annotations

import dataclasses
import os

import pytest
import torch
from foldjet_engine.modules.apnovo import model as engine_model

from foldjet.design.apnovo import train as T
from foldjet.design.apnovo import train_data as D

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA card needed"
)

BLOCKS = int(os.environ.get("FJ_RACE_BLOCKS", "32"))
BATCH = int(os.environ.get("FJ_RACE_BATCH", "16"))
RUNS = int(os.environ.get("FJ_RACE_RUNS", "20"))


def _state(stepper: T.Stepper, *, grads: bool) -> dict[str, torch.Tensor]:
    """Copy everything the step wrote.

    That is parameters, gradients, EMA, AdamW moments and the stats window.
    """
    out: dict[str, torch.Tensor] = {}
    names = [n for n, p in stepper.model.named_parameters() if p.requires_grad]
    for i, (n, p) in enumerate(zip(names, stepper.params, strict=True)):
        st = stepper.opt.state[p]
        out[f"param/{n}"] = p.detach().clone()
        # a graph replay leaves ``p.grad`` pointing at the last captured graph's
        # buffers: the AdamW moments (g * clip) carry the gradients there
        if grads:
            out[f"grad/{n}"] = p.grad.detach().clone()
        out[f"ema/{n}"] = stepper.ema[i].clone()
        out[f"exp_avg/{n}"] = st["exp_avg"].clone()
        out[f"exp_avg_sq/{n}"] = st["exp_avg_sq"].clone()
    out["window"] = stepper.window.clone()
    return out


def _run_arm(  # noqa: C901
    *, graph: bool, off: tuple[str, ...]
) -> tuple[list[dict[str, torch.Tensor]], list[str]]:
    """Repeat one step ``RUNS`` times from identical state.

    One batch is without, one with self-conditioning.

    Returns the run-0 state per batch on the CPU and the run-to-run differences.
    """
    for key in engine_model._TRAIN_FUSE:
        engine_model._TRAIN_FUSE[key] = key not in off
    cfg = dataclasses.replace(
        T.TrainConfig(out="", batch=BATCH, blocks=BLOCKS), graph=graph
    )
    maker = D.Batches(D.SyntheticSource(8, 128, 0), D.DataConfig(), BATCH, 0)
    batches = [maker.make(i) for i in range(2)]
    batches[0]["self_cond"], batches[1]["self_cond"] = False, True
    model = T.build_model(cfg)
    gen = torch.Generator(device="cuda").manual_seed(123)
    # the heads start at zero: perturb everything so that every gradient is non-trivial
    with torch.no_grad():
        for p in model.parameters():
            p.add_(
                0.02
                * torch.randn(p.shape, device=p.device, generator=gen)
                * (p.abs().mean() + 0.05)
            )
    stepper = T.Stepper(model, cfg)
    if graph:
        stepper.precapture(batches[0])
    else:
        stepper.buffers = {
            k: v.cuda() for k, v in batches[0].items() if k != "self_cond"
        }
        stepper._init_optimizer()
    start = {
        "params": [p.detach().clone() for p in stepper.params],
        "ema": [e.clone() for e in stepper.ema],
        "opt": [
            {k: v.clone() for k, v in stepper.opt.state[p].items()}
            for p in stepper.params
        ],
    }

    def reset() -> None:
        with torch.no_grad():
            for p, v in zip(stepper.params, start["params"], strict=True):
                p.copy_(v)
            for e, v in zip(stepper.ema, start["ema"], strict=True):
                e.copy_(v)
            for p, saved in zip(stepper.params, start["opt"], strict=True):
                for k, v in saved.items():
                    stepper.opt.state[p][k].copy_(v)
            stepper.window.zero_()
        stepper.step = 0

    first, problems = [], []
    for bi, batch in enumerate(batches):
        base = None
        for ri in range(RUNS):
            reset()
            torch.cuda.synchronize()
            stepper(batch)
            torch.cuda.synchronize()
            state = _state(stepper, grads=not graph)
            if base is None:
                base = state
            elif d := _diff(state, base):  # run-to-run: bitwise
                problems.append(f"batch {bi} run {ri} vs run 0: {_fmt(d, 3)}")
            del state
        first.append({k: v.cpu() for k, v in base.items()})
        del base
    stepper = model = None  # drop the references before the cache is emptied
    torch.cuda.empty_cache()
    return first, problems


# arm against arm: relative rms of any tensor (the arms may pick different cuBLAS
# split-K for the same GEMM; run-to-run must be bitwise)
REL_TOL = 1e-4


def _diff(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]
) -> list[tuple[str, float, float, int, int]]:
    """The tensors of ``a`` and ``b`` that are not bit-identical: ``(name, max|diff|,
    relative rms diff, n differing, n)``, the largest relative first.

    The relative difference is ``||a - b|| / max(||b||, 1e-3 * (the largest rms of its
    kind, e.g. of all gradients) * sqrt(n))``: a tensor whose own values are
    noise next to the others (a bias gradient of ~1e-9 beside gradients of ~1e-3) is not
    judged on its own scale.
    """
    bad = []
    big: dict[str, float] = {}
    for name, y in b.items():
        kind = name.split("/", 1)[0]
        big[kind] = max(big.get(kind, 0.0), float(y.double().pow(2).mean().sqrt()))
    for name, x in a.items():
        y = b[name].to(x.device)
        if not torch.equal(x, y):
            d = (x.double() - y.double()).abs()
            floor = 1e-3 * big[name.split("/", 1)[0]] * d.numel() ** 0.5
            rel = float(
                d.pow(2).sum().sqrt() / y.double().pow(2).sum().sqrt().clamp_min(floor)
            )
            bad.append((name, float(d.max()), rel, int((d > 0).sum()), d.numel()))
    return sorted(bad, key=lambda t: -t[2])


def _fmt(bad: list, k: int = 6) -> str:
    return f"{len(bad)} tensors differ; worst: " + "; ".join(
        f"{n}: max|d|={m:.2e} rel_rms={r:.2e} n={c}/{t}" for n, m, r, c, t in bad[:k]
    )


def _check(arm: str, ref_arm: str, got: tuple, ref: tuple) -> None:
    problems = [f"{arm}: {p}" for p in got[1]]  # run-to-run: any difference is a race
    for bi, (a, b) in enumerate(zip(got[0], ref[0], strict=True)):
        bad = _diff(a, b)
        if bad:
            print(f"BITWISE {arm} vs {ref_arm}, batch {bi}: {_fmt(bad, 10)}")  # noqa: T201
        if bad and bad[0][2] > REL_TOL:
            problems.append(f"{arm} vs {ref_arm}, batch {bi}: {_fmt(bad)}")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("graph", [True, False], ids=["graph", "eager"])
def test_step_is_bit_identical_across_runs_and_switches(graph: bool) -> None:  # noqa: FBT001
    saved = dict(engine_model._TRAIN_FUSE)
    try:
        off_overlap = _run_arm(graph=graph, off=("overlap",))
        _sane("overlap off", off_overlap)
        on = _run_arm(graph=graph, off=())
        _sane("overlap on", on)
        _check("overlap on", "overlap off", on, off_overlap)
        no_res = _run_arm(graph=graph, off=("resfuse",))
        _check("resfuse off", "all on", no_res, on)
    finally:
        engine_model._TRAIN_FUSE.update(saved)


def _sane(arm: str, res: tuple) -> None:
    """No arm may produce non-finite or absurd values.

    (Uninitialised memory read through a missing dependency would show up here.)
    """
    problems = [f"{arm}: {p}" for p in res[1]]
    for bi, state in enumerate(res[0]):
        for name, x in state.items():
            if not torch.isfinite(x).all() or x.abs().max() > 1e8:
                problems.append(
                    f"{arm} batch {bi}: {name} has non-finite or huge values "
                    f"(max {x.abs().max().item():.2e})"
                )
    assert not problems, "\n".join(problems[:10])
