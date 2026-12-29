"""The optimizer graph against upstream's own optimizers (needs a GPU and upstream)."""

import copy

import pytest

torch = pytest.importorskip("torch")
grouped_muon = pytest.importorskip("rfproteina.utils.grouped_muon")
rfd4_optim = pytest.importorskip("foldjet.design.training.optim")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _build(parameters):
    matrices = [p for p in parameters if p.dim() == 2]
    vectors = [p for p in parameters if p.dim() != 2]
    return [
        grouped_muon.GroupedMuon(matrices, lr=1e-3),
        torch.optim.Adam(vectors, lr=2e-3),
    ]


def _grads(parameters, step):
    generator = torch.Generator(device="cuda").manual_seed(step)
    scale = 10.0 if step % 2 else 0.01  # with and without clipping
    for parameter in parameters:
        value = torch.randn(parameter.shape, device="cuda", generator=generator)
        parameter.grad.copy_(value * scale)


def _upstream_step(optimizers, parameters, clip):
    if any(p.grad.isnan().any() for p in parameters):
        return  # SkipNanGradCallback: no gradient, no change
    for optimizer in optimizers:
        group = optimizer.param_groups[0]["params"]
        torch.nn.utils.clip_grad_norm_(group, clip)
    for optimizer in optimizers:
        optimizer.step()


def test_graph_matches_upstream_through_clipping_schedule_and_nan():
    torch.manual_seed(0)
    shapes = [(32, 16), (32, 16), (16, 48), (24,), (1,), (4, 3, 2)]
    reference = [torch.randn(s, device="cuda").requires_grad_() for s in shapes]
    mine = [p.detach().clone().requires_grad_() for p in reference]
    both = (reference, mine)
    optimizers = [_build(p) for p in both]
    for parameters, own in zip(both, optimizers, strict=True):
        for parameter in parameters:
            parameter.grad = torch.zeros_like(parameter)
        _grads(parameters, 0)
        _upstream_step(own, parameters, 1.0)  # makes the states
    graph = None
    for step in range(1, 8):
        for parameters, own in zip(both, optimizers, strict=True):
            _grads(parameters, step)
            if step == 3:
                parameters[4].grad.fill_(float("nan"))
            for optimizer in own:  # a schedule
                optimizer.param_groups[0]["lr"] = 1e-3 / step
        _upstream_step(optimizers[0], reference, 1.0)
        for parameter in reference:
            parameter.grad.zero_()
        if graph is None:
            graph = rfd4_optim.OptimizerGraph(optimizers[1], clip=1.0, skip_nan=True)
        graph()
        for a, b in zip(reference, mine, strict=True):
            torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-6)
            assert not b.grad.any()
    assert graph.skipped == 1
    for ours, theirs in zip(optimizers[1], optimizers[0], strict=True):
        # state_dict() hands Adam its step counts back
        states = [o.state_dict()["state"] for o in (ours, theirs)]
        assert states[0].keys() == states[1].keys()
        for key, state in states[0].items():
            for name, value in state.items():
                expected = states[1][key][name]
                torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-6)


def test_graph_refuses_what_it_does_not_compute():
    parameter = torch.zeros(3, device="cuda", requires_grad=True)
    parameter.grad = torch.zeros_like(parameter)
    adam = torch.optim.Adam([parameter], lr=1e-3)
    assert "state" in rfd4_optim.unsupported([adam])
    adam.step()
    assert rfd4_optim.unsupported([adam]) is None
    assert "optimizer SGD" in rfd4_optim.unsupported(
        [torch.optim.SGD([parameter], lr=1.0)]
    )
    decayed = copy.deepcopy(adam)
    decayed.param_groups[0]["weight_decay"] = 0.1
    decayed.param_groups[0]["params"] = [parameter]
    assert "weight decay" in rfd4_optim.unsupported([decayed])


def test_fused_muon_matches_the_torch_op_graph(monkeypatch):
    """The engine's fused GroupedMuon passes (H100) against the same graph made of torch ops: through a NaN step."""
    pytest.importorskip("foldjet_engine.kernels.rfd4_optim.cuda.ops")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("the fused passes are H100 kernels")
    torch.manual_seed(0)
    shapes = [
        (96, 32),
        (32, 96),
        (64, 64),
        (64, 64),
        (128, 16),
        (24,),
        (8,),
    ]  # wide, tall, square, repeated, vectors
    runs = {}
    from foldjet.config import scoped_config

    for fused in (False, True):
        with scoped_config({"design.rfd4.fused_opt": fused}):
            torch.manual_seed(1)
            parameters = [
                torch.randn(s, device="cuda").mul(0.1).requires_grad_() for s in shapes
            ]
            optimizers = _build(parameters)
            for parameter in parameters:
                parameter.grad = torch.zeros_like(parameter)
            _grads(parameters, 0)
            _upstream_step(optimizers, parameters, 1.0)  # makes the states
            for parameter in parameters:
                parameter.grad.zero_()
            graph = rfd4_optim.OptimizerGraph(optimizers, clip=1.0, skip_nan=True)
            assert bool(graph._fused) is fused and bool(graph._fused_adam) is fused
        for step in range(1, 6):
            _grads(parameters, step)
            if step == 3:
                parameters[0].grad[0, 0] = float("nan")
            graph()
            assert not any(p.grad.any() for p in parameters)
        runs[fused] = (parameters, optimizers[0], graph.skipped)
    assert runs[False][2] == runs[True][2] == 1
    for a, b in zip(runs[False][0], runs[True][0], strict=True):
        torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)
    for a, b in zip(runs[False][0][:5], runs[True][0][:5], strict=True):
        torch.testing.assert_close(
            runs[True][1].state[b]["momentum_buffer"],
            runs[False][1].state[a]["momentum_buffer"],
            rtol=0,
            atol=0,
        )


def test_fused_average_matches_the_ema_callback():
    """The EMA updated inside the fused kernels equals torch's EMA function run after each step (through a NaN step)."""
    pytest.importorskip("foldjet_engine.kernels.rfd4_optim.cuda.ops")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("the fused passes are H100 kernels")
    from torch.optim.swa_utils import get_ema_multi_avg_fn

    decay = 0.9
    update = get_ema_multi_avg_fn(decay)
    shapes = [(96, 32), (32, 96), (64, 64), (64, 64), (128, 16), (24,), (8,)]
    torch.manual_seed(1)
    parameters = [
        torch.randn(s, device="cuda").mul(0.1).requires_grad_() for s in shapes
    ]
    optimizers = _build(parameters)
    for parameter in parameters:
        parameter.grad = torch.zeros_like(parameter)
    _grads(parameters, 0)
    _upstream_step(optimizers, parameters, 1.0)
    for parameter in parameters:
        parameter.grad.zero_()
    fused = [p.detach().clone() for p in parameters]  # averaged by the kernels
    reference = [p.detach().clone() for p in parameters]  # by the callback's function
    graph = rfd4_optim.OptimizerGraph(
        optimizers,
        clip=1.0,
        skip_nan=True,
        average={id(p): a for p, a in zip(parameters, fused, strict=True)},
        average_weight=1 - decay,
    )
    assert graph.averaged == {id(p) for p in parameters}
    for step in range(1, 6):
        _grads(parameters, step)
        if step == 3:
            parameters[0].grad[0, 0] = float("nan")
        graph()
        update(reference, [p.detach() for p in parameters], None)
    assert graph.skipped == 1
    for a, b in zip(reference, fused, strict=True):
        torch.testing.assert_close(b, a, rtol=0, atol=1e-7)


def test_gemm_beta_matches_baddbmm():
    """ops.gemm_beta (the Newton-Schulz baddbmm reading its addend) against torch.baddbmm, both against fp64: plain and transposed
    operands, wide and tall stacks."""
    ops = pytest.importorskip("foldjet_engine.kernels.rfd4_optim.cuda.ops")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("H100 extension")
    torch.manual_seed(0)
    for m, k, n in ((96, 96, 320), (64, 64, 64), (320, 96, 96)):
        a = torch.randn(3, m, k, device="cuda").bfloat16()
        bt = torch.randn(3, n, k, device="cuda").bfloat16()
        c = torch.randn(3, m, n, device="cuda").bfloat16()
        for b in (bt.transpose(-1, -2), bt.transpose(-1, -2).contiguous()):
            got = ops.gemm_beta(a, b, c, alpha=-4.7750, beta=2.0315)
            ref = torch.baddbmm(c, a, b, beta=2.0315, alpha=-4.7750)
            exact = torch.baddbmm(
                c.double(), a.double(), b.double(), beta=2.0315, alpha=-4.7750
            )
            err_got, err_ref = (
                (x.double() - exact).pow(2).mean().sqrt() for x in (got, ref)
            )
            assert got.dtype == torch.bfloat16 and got.shape == ref.shape
            assert err_got <= 1.05 * err_ref + 1e-6
            torch.testing.assert_close(got, ref, rtol=1.6e-2, atol=1e-2)
