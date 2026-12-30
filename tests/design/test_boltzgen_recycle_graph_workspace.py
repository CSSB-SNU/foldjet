"""A recycle graph keeps its own cuBLAS workspace: a later capture, or a clear of torch's workspaces, must not take it from under a replay."""

import pytest
import torch

from foldjet.models.design import boltzgen_train as bt

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graphs need a CUDA GPU"
)


class _SplitK(torch.nn.Module):
    """One fp32 GEMM with a skinny output and a long contraction: cuBLAS runs it split-K, in the handle's workspace."""

    def forward(self, x, w):
        return torch.bmm(x, w)


class _Other(torch.nn.Module):
    def forward(self, y):
        return y @ y.T


def _drive(runner, *args):
    """Eager call (records the reads), capturing call, then a replay: the replayed output."""
    with torch.no_grad():
        runner(*args)
        runner(*args)
        return runner(*args)


def test_replay_survives_clearing_the_cublas_workspaces():
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        x = torch.randn(1, 1024, 1824, device="cuda")
        w = torch.randn(1, 1824, 3, device="cuda")
        y = torch.randn(512, 512, device="cuda")
        a = bt.GraphedNoGrad(_SplitK().cuda().train(), "split_k")
        b = bt.GraphedNoGrad(_Other().cuda().train(), "other")
        expected = torch.bmm(x, w)
        _drive(a, x, w)
        _drive(b, y)
        assert a.captures == 1 and b.captures == 1, (a.off, b.off)
        # what a later capture, a release of another graph's pool or a caller's empty_cache does to torch's workspaces
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        replays = a.replays
        with torch.no_grad():
            for _ in range(3):
                out = a(x, w)
                torch.cuda.synchronize()
                assert torch.allclose(out, expected, rtol=1e-4, atol=1e-3)
        assert a.replays == replays + 3
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
