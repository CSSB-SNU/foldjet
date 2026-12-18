"""A graphed stack's parameter gradients accumulate over micro-batches: the replay of the backward graph must not rewrite ``param.grad``.

``torch.cuda.make_graphed_callables`` returns the backward graph's static buffers and autograd's ``AccumulateGrad`` keeps a gradient nobody else
references as ``param.grad`` (when it is ``None``); the next replay (the next micro-batch of a gradient accumulation, or another graph of the shared
pool) then writes into it (BoltzGen training: non-finite gradients in a few random weights per run, 4 of 4 runs on H100)."""

import pytest
import torch

from foldjet.design.boltzgen import train as t
from foldjet.models.execution import make_graphed

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a CUDA GPU")


def _accumulated(owned: bool) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4)).cuda()
    xs = [torch.randn(8, 16, device="cuda", requires_grad=True) for _ in range(3)]
    reference = []
    for x in xs:
        net.zero_grad(set_to_none=True)
        net(x).square().sum().backward()
        reference.append(net[0].weight.grad.clone())
    expected = sum(reference)
    net.zero_grad(set_to_none=True)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.0)
    graphed = make_graphed(net, (xs[0].detach().clone().requires_grad_(),))
    undo = t.own_gradient_buffers(optimizer, net.parameters()) if owned else None
    for cycle in range(2):  # the second cycle is after zero_grad (what Lightning does between optimiser steps)
        for x in xs:
            graphed(x).square().sum().backward()
        torch.cuda.synchronize()
        got = net[0].weight.grad.clone()
        if cycle == 0:
            optimizer.zero_grad()
    if undo is not None:
        undo()
    return got, expected


def test_accumulation_over_replays_sums_every_micro_batch():
    got, expected = _accumulated(owned=True)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)
