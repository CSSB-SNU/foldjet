"""On an H100 a kernel backend gets BoltzGen's pair and single in fp32 (upstream's layout), not bf16: the engine's fp32 residual stream keeps the
trunk at upstream's accuracy (a bf16 pair costs 5-6x upstream's error vs fp64).  ``FOLDJET_BOLTZGEN_SINGLE=bf16`` opts out."""

from types import SimpleNamespace

import pytest
import torch

from foldjet.design import boltzgen as b

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="the fp32 pair stream is an H100 path"
)


def _call():
    pair = torch.randn(1, 20, 20, 8, device="cuda")
    residue = torch.ones(1, 20, dtype=torch.bool, device="cuda")
    return pair, residue, torch.randn(1, 20, 6, device="cuda")


@torch.no_grad()
def test_default_is_fp32_pair_and_single(monkeypatch):
    monkeypatch.delenv("FOLDJET_BOLTZGEN_SINGLE", raising=False)
    ready = b._prepare(SimpleNamespace(backend="cuda", training=False), *_call())
    assert ready.pair.dtype == torch.float32 and ready.single.dtype == torch.float32
    assert ready.pair.shape[1] % b.BUCKET == 0 and ready.single.shape[1] == ready.pair.shape[1]


@torch.no_grad()
def test_env_opts_out_to_bf16(monkeypatch):
    monkeypatch.setenv("FOLDJET_BOLTZGEN_SINGLE", "bf16")
    ready = b._prepare(SimpleNamespace(backend="cuda", training=False), *_call())
    assert ready.pair.dtype == torch.bfloat16 and ready.single.dtype == torch.bfloat16


@torch.no_grad()
def test_pytorch_backend_untouched(monkeypatch):
    monkeypatch.delenv("FOLDJET_BOLTZGEN_SINGLE", raising=False)
    ready = b._prepare(SimpleNamespace(backend="pytorch", training=False), *_call())
    assert ready.pair.dtype == torch.float32 and ready.pair.shape[1] == 20


def test_training_and_grad_calls_keep_the_bf16_pair(monkeypatch):
    """The engine's fp32 pair stream is inference only (no backward): a grad-enabled or training call takes the bf16 pair, the single fp32."""
    monkeypatch.delenv("FOLDJET_BOLTZGEN_SINGLE", raising=False)
    ready = b._prepare(SimpleNamespace(backend="cuda", training=True), *_call())
    assert ready.pair.dtype == torch.bfloat16 and ready.single.dtype == torch.float32
