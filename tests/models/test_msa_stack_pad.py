"""``graph.run_msa_stack``: the MSA padded to whole tiles ONCE for the stack (H100 cuda route) equals the per-block padded calls (one pad + one cut copy per block) bit for bit on
the real region: the final pair bit for bit, the gradients of the parameters and the inputs to the accumulation order of fp32 reductions."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from foldjet.models.modules.dense.spec import spec_for
from foldjet.models.modules.engine import graph

pytestmark = [pytest.mark.gpu]
_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _blocks(family: str, layers: int):
    spec = replace(spec_for(family, "fast"), msa_layers=layers)
    torch.manual_seed(0)
    blocks = torch.nn.ModuleList(
        graph.EvoformerBlock(spec, spec.msa_channel, spec.pair_channel, spec.pair_heads)
        for _ in range(layers)
    ).cuda()
    with torch.no_grad():
        gen = torch.Generator(device="cuda").manual_seed(1)
        for p in blocks.parameters():
            p.copy_(
                0.08 * torch.randn(p.shape, device="cuda", generator=gen)
                if p.ndim > 1
                else 1.0 + 0.05 * torch.randn(p.shape, device="cuda", generator=gen)
            )
    for m in blocks.modules():
        if hasattr(m, "set_backend") and "cuda" in getattr(m, "backends", ()):
            m.set_backend("cuda")
    return spec, blocks


@pytest.mark.skipif(not _H100, reason="H100 (sm_90)")
def test_odd_depth_is_not_stack_padded() -> None:
    spec, blocks = _blocks("boltz2", 1)
    assert (
        blocks[0].tile_shape(
            torch.zeros(33, 136, spec.msa_channel, device="cuda", dtype=torch.bfloat16)
        )
        is None
    )


@pytest.mark.skipif(not _H100, reason="H100 (sm_90)")
@pytest.mark.parametrize("family", ["boltz2"])
@pytest.mark.parametrize(("rows", "length"), [(64, 240), (96, 136)])
def test_run_msa_stack_equals_the_per_block_padded_calls(
    family: str, rows: int, length: int
) -> None:
    spec, blocks = _blocks(family, 2)
    assert blocks[0].msa_attention1.backend == "cuda"
    gen = torch.Generator(device="cuda").manual_seed(2)
    msa0 = torch.randn(rows, length, spec.msa_channel, device="cuda", generator=gen)
    pair0 = torch.randn(length, length, spec.pair_channel, device="cuda", generator=gen)
    tokens = torch.ones(length, device="cuda")
    tokens[-5:] = 0
    pair_mask = tokens[:, None] * tokens[None, :]
    msa_mask = (
        torch.rand(rows, length, device="cuda", generator=gen) > 0.2
    ).float() * tokens
    msa_mask[0] = tokens

    def run(stacked: bool):
        for p in blocks.parameters():
            p.grad = None
        m, z = (
            msa0.bfloat16().requires_grad_(True),
            pair0.bfloat16().requires_grad_(True),
        )
        with torch.autocast("cuda", torch.bfloat16):
            if stacked:
                assert blocks[0].tile_shape(m) is not None
                om, oz = graph.run_msa_stack(blocks, m, z, msa_mask, pair_mask)
            else:
                om, oz = m, z
                for b in blocks:
                    om, oz = b(msa=om, pair=oz, msa_mask=msa_mask, pair_mask=pair_mask)
        (oz.float().square().sum()).backward()
        return (
            om,
            oz,
            [
                m.grad,
                z.grad,
                *(p.grad for p in blocks.parameters() if p.grad is not None),
            ],
        )

    _, z_ref, g_ref = run(False)
    _, _, g_ref2 = run(False)
    _, z_got, g_got = run(True)
    assert torch.equal(z_ref, z_got)
    assert len(g_ref) == len(g_got)

    def rel(ga, gb):
        return max(
            float(
                (a.float() - b.float()).pow(2).mean().sqrt()
                / b.float().pow(2).mean().sqrt().clamp_min(1e-30)
            )
            for a, b in zip(ga, gb, strict=True)
        )

    # fp32 weight-gradient reductions run over a different row count: equal up to accumulation order (the run-to-run noise of the per-block route is the yardstick)
    worst, noise = rel(g_ref, g_got), rel(g_ref, g_ref2)
    print(
        "worst relative rms of a gradient:",
        worst,
        "run-to-run noise of the per-block route:",
        noise,
    )
    names = ["msa", "pair", *(n for n, p in blocks.named_parameters())]
    for n, a, b in zip(names, g_ref, g_got, strict=False):
        e = float(
            (a.float() - b.float()).pow(2).mean().sqrt()
            / b.float().pow(2).mean().sqrt().clamp_min(1e-30)
        )
        if e > 1e-6:
            print("DIFF", n, e)
    assert worst <= max(2e-3, 2 * noise)
