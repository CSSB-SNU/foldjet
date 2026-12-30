"""The generate command's pipeline pieces: ``fused.Ahead`` (host work of batch k + 1 beside batch k), ``fused.Download``, the in-place hand-over of ``apnovo.runner``."""

from __future__ import annotations

import dataclasses
import threading
import time

import pytest
import torch

from foldjet.models.design.models.apnovo import runner
from foldjet.models.design.shared import fused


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
            time.sleep(
                0.05
            )  # the consumer is slower: the producer waits for its permit
            with lock:
                assert (
                    len(produced) - len(seen) <= 3
                )  # the item held, the one ahead, and the one being built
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


def _keys(value: float):
    from foldjet_engine.modules.apnovo.model import _StaticKeys

    base = torch.full((2, 5), value)
    return _StaticKeys(
        ("old",),
        (torch.full((2,), value), (torch.full((1,), value), 3)),
        torch.full((2, 3), value),
        torch.full((2, 3), value),
        base[:, None, None, :].expand(-1, 4, 7, -1),
        torch.full((2, 2), value),
    )


def test_the_engines_in_place_copy_writes_through_the_base_of_an_expanded_view():
    pytest.importorskip("foldjet_engine.modules.apnovo")
    old, new = _keys(1.0), _keys(2.0)
    assert old.compatible(new) and runner._same_side(old, new)
    held = [old.khat, old.cb, old.unindexed[0], old.unindexed[1][0]]
    pointers = [t.data_ptr() for t in held]
    old.copy_from(new)
    assert [t.data_ptr() for t in held] == pointers
    assert all(float(t.max()) == 2.0 and float(t.min()) == 2.0 for t in held)
    assert old.sig == (
        "old",
    )  # the signature is the caller's (the model's ``rebind_static``)
    assert not old.compatible(dataclasses.replace(new, khat=torch.zeros(2, 4)))
    assert not runner._same_side(old, None) and runner._same_side(None, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_download_gives_what_float_cpu_numpy_gives():
    x = torch.randn(3, 5, 2, device="cuda").bfloat16()
    ids = torch.arange(12, device="cuda").view(3, 4)
    coords, aatype = fused.Download(x, ids).arrays()
    assert coords.dtype.name == "float32"
    assert (coords == x.float().cpu().numpy()).all()
    assert (aatype == ids.cpu().numpy()).all()


def test_noise_drawn_into_buffers_is_the_same_draw():
    from foldjet.models.design.models.apnovo import sampler

    cfg = sampler.SamplingConfig(num_timesteps=5)
    device = torch.device("cpu")
    plain = sampler.draw_noise(7, [3, 9], 0, cfg, 6, 2, device)
    out = tuple(torch.full_like(t, float("nan")) for t in plain[1:])
    into = sampler.draw_noise(7, [3, 9], 0, cfg, 6, 2, device, out=out)
    assert all(
        a is b for a, b in zip(into[1:], out, strict=True)
    )  # written in place, and returned
    assert all(torch.equal(a, b) for a, b in zip(plain, into, strict=True))
    assert sampler.noise_bytes(2, 5, 6, 2) == 4 * sum(t.numel() for t in plain[1:])
    # a design's noise is a function of (seed, index) only, wherever it sits in the batch
    alone = sampler.draw_noise(7, [9], 0, cfg, 6, 2, device)
    assert torch.equal(alone[1][0], plain[1][1])


def _run_stub(
    batch: int = 8,
    steps: int = 500,
    length: int = 256,
    atoms: int = 37,
    device: str = "cuda",
):
    import types

    z = lambda *shape: torch.empty(*shape, device="meta")
    base = types.SimpleNamespace(
        nx=z(batch, steps, length, atoms, 3),
        nc=z(batch, steps, length, atoms, 3),
        gu=z(batch, steps, length, 21),
    )
    return types.SimpleNamespace(base=base, b=batch, device=torch.device(device))


def test_lookahead_is_chosen_while_the_card_keeps_its_reserve_free():
    run = _run_stub()
    need = runner.lookahead_bytes(run)
    noise = 4 * 8 * 500 * 256 * (2 * 37 * 3 + 21)
    assert need == noise + noise // 8  # one more batch of noise and one design's draw
    gib = 1 << 30
    assert runner.use_lookahead("auto", run, free=need + runner.RESERVE)
    assert not runner.use_lookahead("auto", run, free=need + runner.RESERVE - 1)
    assert not runner.use_lookahead("auto", run, free=0)
    assert runner.use_lookahead(
        "auto", run, free=80 * gib
    )  # an 80 GB card with a 1 GB batch
    assert runner.use_lookahead("ahead", run, free=0) and not runner.use_lookahead(
        "single", run, free=80 * gib
    )  # forced
    assert runner.use_lookahead(
        "auto", _run_stub(device="cpu"), free=0
    )  # no card: nothing to save
    with pytest.raises(ValueError, match="noise mode"):
        runner.use_lookahead("sometimes", run)
