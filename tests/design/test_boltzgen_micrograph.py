"""The whole micro-batch (forward, loss, backward, accumulation) as one CUDA graph: gradients, randomness, logging and dispatch.

A toy ``training_step`` with the draws of BoltzGen's (dropout mask, noise, random scale from the device generator) stands for the model: what
:class:`foldjet.design.boltzgen.micrograph.MicroBatchGraph` must keep is checked on it, on the GPU only."""

import time

import pytest
import torch

from foldjet.design.boltzgen import micrograph
from foldjet.design.boltzgen import train as t

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a CUDA GPU")


class _Toy(torch.nn.Module):
    log_loss_every_steps = 1
    global_step = 0

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 16)).cuda()
        self.unused = torch.nn.Linear(4, 4).cuda()
        self.timestamp = time.time()
        self.logged: list[tuple[str, torch.Tensor]] = []

    def log(self, name, value, **_kwargs):  # noqa: ANN001, ANN201
        self.logged.append((name, value))

    def training_log(self):  # noqa: ANN201
        pass

    def training_step(self, batch, batch_idx):  # noqa: ANN001, ANN201, ARG002
        x = batch["x"]
        keep = torch.rand_like(x) > 0.25  # a dropout mask
        sigma = torch.randn((x.shape[0], 1), device=x.device).exp()  # a noise level
        h = self.net(torch.where(keep, x, torch.zeros_like(x)) + sigma * torch.randn_like(x))
        loss = (h - batch["y"]).square().mean()
        self.log("train/loss", loss)
        return loss


def _batch(rows: int = 8):  # noqa: ANN202
    g = torch.Generator(device="cuda")
    g.manual_seed(3)
    return {
        "x": torch.randn(rows, 16, device="cuda", generator=g),
        "y": torch.randn(rows, 16, device="cuda", generator=g),
        "id": "toy",
    }


def _setup(accumulate: int = 1):  # noqa: ANN202
    model = _Toy()
    owned = t.OwnedGrads()
    runner = micrograph.MicroBatchGraph(model, owned, accumulate=accumulate, draws=lambda _m: (0, 0))
    return model, owned, runner


def _warm(runner, batch):  # noqa: ANN001, ANN202
    for _ in range(micrograph.GLOBAL_WARM + 1):  # the eager calls, then the capture (which also replays)
        runner(dict(batch), 0).backward()


def test_replayed_gradients_equal_eager_under_one_seed():
    batch = _batch()
    model, owned, runner = _setup()
    reference = []
    for seed in (11, 12, 13):
        torch.manual_seed(seed)
        model.zero_grad(set_to_none=True)
        loss = model.training_step(dict(batch), 0)
        loss.backward()
        reference.append((float(loss), [p.grad.clone() for p in model.net.parameters()]))
    _warm(runner, batch)
    for seed, (want_loss, want) in zip((11, 12, 13), reference, strict=True):
        owned.zero()
        for p, b in owned.buffers.items():
            p.grad = b
        torch.manual_seed(seed)
        loss = runner(dict(batch), 0)
        loss.backward()  # Lightning's backward: reaches only the returned leaf
        torch.cuda.synchronize()
        assert runner.captures == 1
        assert abs(float(loss) - want_loss) <= 1e-5 * max(1.0, abs(want_loss))
        got = [p.grad for p in model.net.parameters()]
        for g, w in zip(got, want, strict=True):
            torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-6)
    assert runner.replays >= 3
    assert model.unused.weight.grad is None  # a parameter the backward never reaches keeps no gradient, as upstream's


def test_replays_are_not_frozen():
    batch = _batch()
    _model, _owned, runner = _setup()
    _warm(runner, batch)
    losses = [float(runner(dict(batch), 0)) for _ in range(4)]
    assert runner.captures == 1
    assert len(set(losses)) == len(losses), losses  # dropout, noise and sigma are redrawn at every replay


def test_same_seed_same_loss_and_gradients_accumulate_over_replays():
    batch = _batch()
    model, owned, runner = _setup(accumulate=4)
    _warm(runner, batch)
    torch.cuda.synchronize()
    owned.zero()
    torch.manual_seed(5)
    first = float(runner(dict(batch), 0))
    one = [p.grad.clone() for p in model.net.parameters()]
    torch.manual_seed(5)
    second = float(runner(dict(batch), 0))
    assert first == pytest.approx(second, rel=1e-6)
    for p, o in zip(model.net.parameters(), one, strict=True):
        torch.testing.assert_close(p.grad, 2 * o, rtol=1e-4, atol=1e-6)  # two identical micro-batches, summed
    owned.check()


def test_loss_is_divided_by_the_accumulation_count_inside_the_graph():
    batch = _batch()
    ref, _o, runner1 = _setup(accumulate=1)
    model4, owned4, runner4 = _setup(accumulate=4)
    for r in (runner1, runner4):
        _warm(r, batch)
    torch.cuda.synchronize()
    grads = []
    for model, owned, runner in ((ref, _o, runner1), (model4, owned4, runner4)):
        owned.zero()
        torch.manual_seed(9)
        runner(dict(batch), 0)
        grads.append([p.grad.clone() for p in model.net.parameters()])
    for g1, g4 in zip(grads[0], grads[1], strict=True):
        torch.testing.assert_close(g4, g1 / 4, rtol=1e-4, atol=1e-6)


def test_shapes_and_draws_name_the_graph_and_logs_are_graph_tensors():
    model, _owned, runner = _setup()
    small, big = _batch(8), _batch(16)
    for batch in (small, big):
        _warm(runner, batch)
        runner(dict(batch), 0)
    assert runner.captures == 2
    assert len(runner.entries) == 2
    model.logged.clear()
    runner(dict(small), 0)
    names = [n for n, _ in model.logged]
    assert "train/loss" in names
    assert not runner.off


def test_a_step_that_cannot_be_captured_runs_eagerly():
    class Syncing(_Toy):
        def training_step(self, batch, batch_idx):  # noqa: ANN001, ANN201
            loss = super().training_step(batch, batch_idx)
            if float(loss) < 0:  # a host read inside the step: illegal during a capture
                return loss * 0
            return loss

    model = Syncing()
    runner = micrograph.MicroBatchGraph(model, t.OwnedGrads(), draws=lambda _m: (0, 0))
    batch = _batch()
    for _ in range(micrograph.GLOBAL_WARM + 2):
        runner(dict(batch), 0).backward()
    assert runner.off  # said why
    assert runner.captures == 0
    assert float(runner(dict(batch), 0)) >= 0.0  # and the step still works eagerly
