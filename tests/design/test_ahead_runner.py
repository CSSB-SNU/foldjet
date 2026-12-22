# ruff: noqa: E501, ANN202
"""The generate command's pipeline pieces: ``fused.Ahead`` (host work of batch k + 1 beside batch k), ``fused.Download``, the in-place hand-over of ``apnovo.runner``."""

from __future__ import annotations

import dataclasses
import threading
import time

import pytest
import torch

from foldjet.design import fused
from foldjet.design.apnovo import runner


def test_ahead_keeps_order_and_never_runs_more_than_one_item_ahead():
    produced, lock = [], threading.Lock()

    def items():
        for i in range(6):
            with lock:
                produced.append(i)
            yield i

    seen = []
    with fused.Ahead(items(), 1) as ahead:
        for item in ahead:
            time.sleep(0.05)  # the consumer is slower: the producer waits for its permit
            with lock:
                assert len(produced) - len(seen) <= 3  # the item held, the one ahead, and the one being built
            seen.append(item)
    assert seen == list(range(6))


def test_ahead_raises_the_producers_error_at_its_item_and_close_stops_it():
    def items():
        yield 0
        msg = "boom"
        raise ValueError(msg)

    with fused.Ahead(items(), 1) as ahead:
        assert next(ahead) == 0
        with pytest.raises(ValueError, match="boom"):
            next(ahead)

    endless = fused.Ahead(iter(int, 1), 1)  # produces zeros for ever
    assert next(endless) == 0
    endless.close()  # returns: the producer is waiting for a permit and is released


@dataclasses.dataclass
class _Keys:
    sig: tuple
    khat: torch.Tensor
    cb: torch.Tensor
    unindexed: tuple


def _keys(value: float) -> _Keys:
    base = torch.full((2, 5), value)
    return _Keys(("old",), torch.full((2, 3), value), base[:, None, None, :].expand(-1, 4, 7, -1), (torch.full((2,), value), (torch.full((1,), value), 3)))


def test_assign_writes_in_place_through_the_base_of_an_expanded_view():
    old, new = _keys(1.0), _keys(2.0)
    assert runner._like(old, new)
    held = [old.khat, old.cb, old.unindexed[0], old.unindexed[1][0]]
    pointers = [t.data_ptr() for t in held]
    runner._assign(old, new)
    assert [t.data_ptr() for t in held] == pointers
    assert all(float(t.max()) == 2.0 and float(t.min()) == 2.0 for t in held)
    assert old.sig == ("old",)  # the signature is the caller's to recompute
    assert not runner._like(old, dataclasses.replace(new, khat=torch.zeros(2, 4)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_download_gives_what_float_cpu_numpy_gives():
    x = torch.randn(3, 5, 2, device="cuda").bfloat16()
    ids = torch.arange(12, device="cuda").view(3, 4)
    coords, aatype = fused.Download(x, ids).arrays()
    assert coords.dtype.name == "float32"
    assert (coords == x.float().cpu().numpy()).all()
    assert (aatype == ids.cpu().numpy()).all()
