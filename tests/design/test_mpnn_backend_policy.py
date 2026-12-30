"""The MPNN family's backend policy: Triton only on the 5090 / A5000, the pytorch reference on every other card (H100 included)."""

from __future__ import annotations

import inspect

import pytest
import torch

from foldjet.models.design.hallucination import targets
from foldjet.models.design.models.boltzgen import core
from foldjet.models.design.shared.mpnn_backend import (
    mpnn_backend,
    mpnn_backend_for_capability,
)


@pytest.mark.parametrize(
    ("cap", "want"),
    [
        ((9, 0), "pytorch"),
        ((10, 0), "pytorch"),
        ((8, 0), "pytorch"),
        ((8, 6), "triton"),
        ((12, 0), "triton"),
        (None, "pytorch"),
    ],
)
def test_capability_policy(cap, want):
    assert mpnn_backend_for_capability(cap) == want


def test_cpu_is_reference():
    assert mpnn_backend(torch.device("cpu")) == "pytorch"


def test_hallucination_shares_helper(monkeypatch):
    dev = torch.device("cuda", 0)
    for cap, want in (((9, 0), "pytorch"), ((12, 0), "triton")):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda _d=None, c=cap: c
        )
        assert targets._mpnn_backend(dev) == want == mpnn_backend(dev)


def test_boltzgen_engine_mpnn_uses_policy():
    src = inspect.getsource(core.engine_mpnn)
    assert "mpnn_backend(dev)" in src
    assert '"triton"' not in src
