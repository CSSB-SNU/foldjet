"""af2_modcheck.py [L=215]: every engine module the AF2 design step connects, forward
and backward in isolation against the SAME module on
its fp64 reference (backend pytorch, float64), as the connector runs it: bf16
activation, fp32 master weights, update only.  For each:
rel rms / max of the output, and of the input gradient (the only gradient a design step
reads) for a random cotangent, plus cosine of the
input gradient.  Weights do not require grad (the design step)."""

import sys

import torch

L = int(sys.argv[1]) if len(sys.argv) > 1 else 215
dev = "cuda"
from foldjet_engine.modules.msa import MSARowAttentionWithPairBias, OuterProductMean
from foldjet_engine.modules.transition import TransitionAF2
from foldjet_engine.modules.triangle import (
    TriangleAttentionAF2,
    TriangleMultiplicationAF2,
)


def init(m, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * (0.15 if p.dim() > 1 else 0.1))
    return m


def stats(name, got, ref):
    got, ref = got.double(), ref.double()
    rms = ((got - ref) ** 2).mean().sqrt() / ref.pow(2).mean().sqrt()
    mx = (got - ref).abs().max() / ref.abs().max()
    cos = torch.dot(got.flatten(), ref.flatten()) / (got.norm() * ref.norm())
    return f"{name} rel rms {rms.item():.3e} max {mx.item():.3e} cos {cos.item():.6f}"


def run(name, build, inputs, call, ref_call=None):
    torch.manual_seed(0)
    cu = init(build("cuda"), 1).to(dev)
    rf = init(build("pytorch"), 1).to(dev).double()
    for p in list(cu.parameters()) + list(rf.parameters()):
        p.requires_grad_(False)
    xs = [
        t.clone().requires_grad_(True) if t.is_floating_point() else t for t in inputs
    ]
    x64 = [
        t.detach().double().requires_grad_(True) if t.is_floating_point() else t
        for t in inputs
    ]
    # activation in bf16 for the kernel; the reference sees exactly the bf16 values
    xb = [
        t.detach().to(torch.bfloat16).requires_grad_(t.is_floating_point())
        if t.is_floating_point()
        else t
        for t in xs
    ]
    x64 = [
        t.detach().double().requires_grad_(True) if t.is_floating_point() else t
        for t in xb
    ]
    y = call(cu, xb)
    y64 = (ref_call or call)(rf, x64)
    cot = torch.randn_like(y64) * 0.1
    base = (
        init(build("pytorch"), 1).to(dev).bfloat16()
        # the same module on the reference statements in plain bf16: the floor of a bf16
        # pipeline
    )
    for p in base.parameters():
        p.requires_grad_(False)
    xr = [
        t.detach().clone().requires_grad_(t.is_floating_point())
        if t.is_floating_point()
        else t
        for t in xb
    ]
    yr = call(base, xr)
    gb = torch.autograd.grad(
        y,
        [t for t in xb if t.is_floating_point() and t.requires_grad],
        cot.to(y.dtype),
        allow_unused=True,
    )
    g64 = torch.autograd.grad(
        y64,
        [t for t in x64 if t.is_floating_point() and t.requires_grad],
        cot,
        allow_unused=True,
    )
    print(
        f"MC {name:28s} L={L}: out "
        + stats("", y, y64)
        + " | d(in0) "
        + stats("", gb[0], g64[0]),
        flush=True,
    )
    gr = torch.autograd.grad(
        yr,
        [t for t in xr if t.is_floating_point() and t.requires_grad],
        cot.to(yr.dtype),
        allow_unused=True,
    )
    print(
        f"MC {name:28s}   (plain-bf16 reference statements): out "
        + stats("", yr, y64)
        + " | d(in0) "
        + stats("", gr[0], g64[0]),
        flush=True,
    )
    for i in range(1, len(gb)):
        if gb[i] is not None and g64[i] is not None:
            print(f"MC {name:28s}   d(in{i}) " + stats("", gb[i], g64[i]), flush=True)


pair = torch.randn(1, L, L, 128, device=dev) * 0.6
mask = torch.ones(1, L, dtype=torch.bool, device=dev)
for starting in (True, False):
    run(
        f"triangle attention {'start' if starting else 'end'}",
        lambda b, s=starting: TriangleAttentionAF2(
            128, 4, d_hidden=128, starting=s, p_drop=0.0, backend=b
        ),
        [pair],
        lambda m, x: m(x[0], None, residual=False),
    )
for outgoing in (True, False):
    run(
        f"triangle mult {'out' if outgoing else 'in'}",
        lambda b, o=outgoing: TriangleMultiplicationAF2(
            128, d_hidden=128, outgoing=o, p_drop=0.0, backend=b
        ),
        [pair],
        lambda m, x: m(x[0], None, residual=False),
    )
run(
    "pair transition",
    lambda b: TransitionAF2(128, 4, backend=b),
    [pair],
    lambda m, x: m(x[0], residual=False),
)
msa = torch.randn(1, 2, L, 256, device=dev)
mmask = torch.ones(1, 2, L, dtype=torch.bool, device=dev)
run(
    "outer product mean (S=2)",
    lambda b: OuterProductMean(
        256,
        128,
        32,
        projection_bias=True,
        normalize_before_proj=False,
        count_offset=1e-3,
        master_weights=True,
        backend=b,
    ),
    [msa],
    lambda m, x: m(x[0], mmask),
)
run(
    "msa row attention + pair bias",
    lambda b: MSARowAttentionWithPairBias(256, 128, 8, 32, p_drop=0.0, backend=b),
    [msa, pair],
    lambda m, x: m(x[0], x[1], mmask) - x[0],
)
