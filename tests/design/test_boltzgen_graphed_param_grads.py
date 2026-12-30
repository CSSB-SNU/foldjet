"""A graphed stack accumulates its parameters' gradients inside its backward graph, into buffers that never move.

``torch.cuda.make_graphed_callables`` hands the backward graph's static buffers back to autograd: ``AccumulateGrad`` keeps one as ``param.grad``
(when it is ``None``), and the next replay (the next micro-batch of a gradient accumulation, or another graph of the shared pool) writes into it
(BoltzGen training: ``g2 + g2``, non-finite gradients in a few random weights per run, 4 of 4 runs on H100). ``make_graphed_accumulating`` adds the
gradients into persistent ``OwnedGrads`` buffers inside the graph instead: no ``AccumulateGrad`` per parameter (1054 eager ``add_`` per
micro-batch) and nothing aliasing a graph."""

import pytest
import torch

from foldjet.models.design.models.boltzgen import train as t
from foldjet.models.execution import make_graphed_accumulating

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graphs need a CUDA GPU"
)


def _net() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(16, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4)
    ).cuda()


class _Body(torch.nn.Module):
    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.net(x)
        return y, y.square()


def _eager(net: torch.nn.Module, xs: list[torch.Tensor]) -> list[torch.Tensor]:
    net.zero_grad(set_to_none=True)
    for x in xs:
        _loss(net(x)).backward()
    return [p.grad.clone() for p in net.parameters()]


def _loss(y: torch.Tensor) -> torch.Tensor:
    return y.square().sum()


def _graphed(net: torch.nn.Module, xs: list[torch.Tensor], *, x_grad: bool):
    owned = t.OwnedGrads()
    net.zero_grad(set_to_none=True)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.0)
    sample = (xs[0].detach().clone().requires_grad_(x_grad),)
    graphed = make_graphed_accumulating(_Body(net), sample, owned.buffer)
    undo = owned.attach(optimizer)
    return owned, optimizer, graphed, undo


def test_accumulation_over_replays_sums_every_micro_batch():
    net = _net()
    xs = [torch.randn(8, 16, device="cuda", requires_grad=True) for _ in range(3)]
    expected = _eager(net, xs)
    owned, optimizer, graphed, undo = _graphed(net, xs, x_grad=True)
    for _cycle in range(
        3
    ):  # later cycles come after zero_grad (what Lightning does between optimiser steps)
        for x in xs:
            _loss(graphed(x)[0]).backward()
        torch.cuda.synchronize()
        owned.check()
        for p, e in zip(net.parameters(), expected, strict=True):
            torch.testing.assert_close(p.grad, e, rtol=1e-4, atol=1e-5)
        optimizer.zero_grad()
        assert all(float(p.grad.abs().max()) == 0.0 for p in net.parameters())
    undo()


def test_input_gradient_is_still_returned_and_arguments_without_grad_work():
    net = _net()
    x = torch.randn(8, 16, device="cuda", requires_grad=True)
    net.zero_grad(set_to_none=True)
    _loss(net(x)).backward()
    reference = x.grad.clone()
    for x_grad in (True, False):
        _owned, _optimizer, graphed, undo = _graphed(net, [x], x_grad=x_grad)
        live = x.detach().clone().requires_grad_(x_grad)
        _loss(
            graphed(live)[0]
        ).backward()  # an argument that needs no gradient: the anchor keeps the parameters' gradients flowing
        torch.cuda.synchronize()
        assert float(net[0].weight.grad.abs().sum()) > 0.0
        if x_grad:
            torch.testing.assert_close(live.grad, reference, rtol=1e-4, atol=1e-5)
        else:
            assert live.grad is None
        undo()


def test_two_graphs_sharing_parameters_interleaved():
    net = _net()
    xs = [torch.randn(8, 16, device="cuda") for _ in range(2)]
    ys = [
        torch.randn(4, 16, device="cuda") for _ in range(2)
    ]  # another shape: another graph over the same parameters
    expected = _eager(net, xs + ys)
    owned = t.OwnedGrads()
    net.zero_grad(set_to_none=True)
    a = make_graphed_accumulating(_Body(net), (xs[0].clone(),), owned.buffer)
    b = make_graphed_accumulating(_Body(net), (ys[0].clone(),), owned.buffer)
    for x, y in zip(xs, ys, strict=True):
        _loss(a(x)[0]).backward()
        _loss(b(y)[0]).backward()
    torch.cuda.synchronize()
    for p, e in zip(net.parameters(), expected, strict=True):
        torch.testing.assert_close(p.grad, e, rtol=1e-4, atol=1e-5)


def test_unused_parameter_gets_no_gradient_and_packed_halves_land_in_the_fused_rows(
    monkeypatch,
):
    from foldjet.models.design.models.boltzgen import core

    fused = torch.nn.Parameter(torch.randn(8, 4, device="cuda"))
    halves = tuple(
        torch.nn.Parameter(fused.detach()[i * 4 : (i + 1) * 4]) for i in range(2)
    )
    unused = torch.nn.Parameter(torch.randn(3, device="cuda"))
    monkeypatch.setattr(core, "_PACKED", [(fused, halves)])

    class Body(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.halves = halves  # NOT registered: parameters() does not list them, autograd reaches them
            self.unused = unused

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
            return (x @ self.halves[0].T + (x @ self.halves[1].T).square(),)

    x = torch.randn(5, 4, device="cuda")
    body = Body()
    ref = [h.detach().clone().requires_grad_() for h in halves]
    (x @ ref[0].T + (x @ ref[1].T).square()).sum().backward()
    owned = t.OwnedGrads()
    graphed = make_graphed_accumulating(body, (x.clone(),), owned.buffer)
    for _ in range(2):
        graphed(x)[0].sum().backward()
    torch.cuda.synchronize()
    assert (
        fused.grad is not None and halves[0].grad is None and halves[1].grad is None
    )  # sync_packed_gradients skips the halves
    torch.testing.assert_close(fused.grad[:4], 2 * ref[0].grad)
    torch.testing.assert_close(fused.grad[4:], 2 * ref[1].grad)
    assert unused.grad is None or float(unused.grad.abs().max()) == 0.0
