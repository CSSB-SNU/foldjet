# ruff: noqa: E501, ANN202, FBT003, PLR2004
"""``foldjet.design.graphs.capture_step``: the one step capture, and the engine's static scopes it applies (``static`` / ``model`` / env switches)."""

import pytest

torch = pytest.importorskip("torch")

from foldjet.design import graphs  # noqa: E402


def test_static_mode_follows_the_argument_and_the_switches(monkeypatch):
    monkeypatch.delenv("FOLDJET_STATIC", raising=False)
    monkeypatch.delenv("FOLDJET_STATIC_DEMO", raising=False)
    assert graphs.static_mode("inputs", "demo") == "inputs"
    assert graphs.static_mode("weights") == "weights"
    assert graphs.static_mode(None, "demo") is None
    monkeypatch.setenv("FOLDJET_STATIC_DEMO", "weights")
    assert graphs.static_mode("inputs", "demo") == "weights"
    assert graphs.static_mode("inputs", "other") == "inputs"
    monkeypatch.setenv("FOLDJET_STATIC_DEMO", "0")
    assert graphs.static_mode("inputs", "demo") is None
    monkeypatch.delenv("FOLDJET_STATIC_DEMO")
    monkeypatch.setenv("FOLDJET_STATIC", "0")
    assert graphs.static_mode("inputs", "demo") is None


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")


def _flags():
    from foldjet_engine.kernels import _capture

    return _capture._STATIC[0], _capture._STATIC_INPUTS[0]  # noqa: SLF001


@cuda
@pytest.mark.parametrize("static", ["inputs", "weights", None])
def test_a_capture_under_each_scope_replays_what_eager_computes_and_leaves_the_scopes(static, monkeypatch):
    monkeypatch.delenv("FOLDJET_STATIC", raising=False)
    layer = torch.nn.Linear(64, 64, device="cuda").requires_grad_(False)
    x = torch.randn(8, 64, device="cuda")
    out = torch.zeros(8, 64, device="cuda")

    def body():
        out.copy_(torch.nn.functional.gelu(layer(x)))

    graph, _ = graphs.capture_step(body, static=static, model="demo")
    assert _flags() == (False, False)  # the scopes were left
    assert (getattr(graph, "static_tables", None) is not None) == (static == "inputs")
    for _ in range(3):  # the input changes between replays: only the weights are static
        x.copy_(torch.randn(8, 64, device="cuda"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, torch.nn.functional.gelu(layer(x)), rtol=1e-5, atol=1e-6)
    assert isinstance(graphs.refresh_static(graph), int)


@cuda
def test_around_switches_the_static_scopes_off():
    import contextlib

    seen = []
    layer = torch.nn.Linear(16, 16, device="cuda").requires_grad_(False)
    x = torch.randn(4, 16, device="cuda")

    def body():
        seen.append(_flags())
        return layer(x)

    graph, _ = graphs.capture_step(body, around=contextlib.nullcontext(), static="inputs", model="demo")
    assert all(flags == (False, False) for flags in seen)
    assert getattr(graph, "static_tables", None) is None


@cuda
def test_the_inputs_scope_is_on_during_warmup_and_capture(monkeypatch):
    monkeypatch.delenv("FOLDJET_STATIC", raising=False)
    seen = []
    x = torch.randn(4, 16, device="cuda")

    def body():
        seen.append(_flags())
        return x * 2

    graphs.capture_step(body, static="inputs")
    assert len(seen) == 3 and all(flags == (True, True) for flags in seen)
    seen.clear()
    graphs.capture_step(body, static="weights")
    assert all(flags == (True, False) for flags in seen)
    seen.clear()
    monkeypatch.setenv("FOLDJET_STATIC", "0")
    graphs.capture_step(body, static="inputs")
    assert all(flags == (False, False) for flags in seen)
