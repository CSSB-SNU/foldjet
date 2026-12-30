"""A connected stack's CUDA graph keeps its own cuBLAS workspace: a later capture, or a clear of torch's workspaces, must not take it from under a replay.

BoltzGen's ``FOLDJET_BOLTZGEN_SINGLE=fp32`` run died with cudaErrorIllegalAddress in a later item once shapes cycled past ``MAX_GRAPHS``: the fp32
single track's GEMMs run split-K in torch's per-(handle, stream) workspace, a graph bakes that address in, and the next capture's empty_cache
released it (docs: ``foldjet.models.execution.own_cublas_workspace``)."""

import pytest
import torch

from foldjet.models.design.models.boltzgen import core as b

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graphs need a CUDA GPU"
)


class _SplitK(torch.nn.Module):
    """One fp32 GEMM with a skinny output and a long contraction: cuBLAS runs it split-K, in the handle's workspace."""

    def forward(self, x, w):
        return torch.bmm(x, w)


def test_replay_survives_a_workspace_clear(monkeypatch):
    monkeypatch.setattr(b, "CAPTURE_AFTER", 1)
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        x = torch.randn(1, 1024, 1824, device="cuda")
        w = torch.randn(1, 1824, 3, device="cuda")
        runner = b._Graphed(_SplitK().cuda().eval())
        with torch.no_grad():
            runner(x, w)  # captures (CAPTURE_AFTER 1)
            assert runner.captured == 1, runner.off
            torch._C._cuda_clearCublasWorkspaces()  # what a later capture / a freed pool does to torch's workspaces
            torch.cuda.empty_cache()
            expected = torch.bmm(x, w)
            for _ in range(3):
                torch.testing.assert_close(runner(x, w), expected, rtol=1e-4, atol=1e-3)
                torch.cuda.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
