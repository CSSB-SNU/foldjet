"""g3_geom_check2.py L [B]: which part of the fused geometry moves the Genie 3 output: the model's forward with the reference geometry, with the engine's kernel, and with the kernel's frames / bins / quaternion swapped for the reference's one at a time."""

import sys
from pathlib import Path

import torch

from foldjet.design.models.genie3.backend import load_model, tight_extent
from foldjet.design.models.genie3.model import (
    build_static,
    distance_bins,
    pair_quaternion,
)

L = int(sys.argv[1])
B = int(sys.argv[2]) if len(sys.argv) > 2 else 16
n = tight_extent(L, (L + 63) // 64 * 64, 10)
dev = torch.device("cuda")
model, _ = load_model(
    Path.home() / "kitenv/genie3/weights/pretrained/v1", dev, precision="bf16"
)
static = build_static(model, [L] * B, n, dev)
gen = torch.Generator(device=dev).manual_seed(5)
x = torch.zeros(B, n, 3, device=dev)
x[:, :L] = torch.cumsum(
    torch.randn(B, L, 3, device=dev, generator=gen), 1
) * 2.2 + 3 * torch.randn(B, L, 3, device=dev, generator=gen)
tid = torch.tensor(500, device=dev)
fr_, ft_, fb_, fq_ = model.engine.pair_geometry(
    x, static.frame_c, static.frame_l, static.frame_r, static.token_mask.float()
)
rr_, tt_ = model.frames(x, static)
rq_ = pair_quaternion(rr_, legacy=False, sign="canonical")
pm_ = static.pair_mask > 0
d_ = (fq_ - rq_).abs().amax(-1)
print(
    "valid-pair quat diff max",
    (d_ * pm_).amax().item(),
    "all-pair max",
    d_.amax().item(),
    "n>1e-3 valid",
    ((d_ > 1e-3) & pm_).sum().item(),
    "invalid",
    ((d_ > 1e-3) & ~pm_).sum().item(),
    "nan",
    torch.isnan(fq_).any().item(),
    torch.isnan(rq_).any().item(),
)
real = model.engine.pair_geometry
res = {}
with torch.no_grad():
    model.engine.fused_geom = False
    res["ref"] = model(static, x, tid)[:, :L]
    res["ref2"] = model(static, x, tid)[:, :L]
    model.engine.fused_geom = True
    res["kernel"] = model(static, x, tid)[:, :L]
    for what in ("rots", "bins", "quat"):

        def mixed(xl, c, l, r, mf, what=what):
            fr, ft, fb, fq = real(xl, c, l, r, mf)
            rr, tt = model.frames(xl, static)
            rb = distance_bins(tt, 0.0, 32.0, 65)
            rq = pair_quaternion(rr, legacy=False, sign="canonical")
            return (
                (rr, tt, fb, fq)
                if what == "rots"
                else ((fr, ft, rb, fq) if what == "bins" else (fr, ft, fb, rq))
            )

        model.engine.pair_geometry = type(
            "W", (), {"__call__": lambda self, *a, mixed=mixed: mixed(*a)}
        )()
        res["kernel+ref " + what] = model(static, x, tid)[:, :L]
    for what in ("clone", "sync", "fp"):

        def mixed2(xl, c, l, r, mf, what=what):
            fr, ft, fb, fq = real(xl, c, l, r, mf)
            if what == "sync":
                torch.cuda.synchronize()
            if what == "fp":
                print(
                    "quat",
                    fq.dtype,
                    tuple(fq.shape),
                    fq.stride(),
                    fq.is_contiguous(),
                    "bins",
                    fb.dtype,
                    tuple(fb.shape),
                    fb.stride(),
                    "rots",
                    fr.dtype,
                    fr.stride(),
                    "trans",
                    ft.stride(),
                )
                rr2, tt2 = model.frames(xl, static)
                rq2 = pair_quaternion(rr2, legacy=False, sign="canonical")
                dd = (fq - rq2).abs().amax(-1)
                print(
                    "IN-FWD quat diff",
                    dd.max().item(),
                    (dd > 1e-3).sum().item(),
                    "xl same",
                    (xl - x).abs().max().item(),
                    "rots diff",
                    (fr - rr2).abs().max().item(),
                    "bins mism",
                    (fb != distance_bins(tt2, 0.0, 32.0, 65)).sum().item(),
                    "pm sum",
                    static.pair_mask.sum().item(),
                    "args",
                    [tuple(a.shape) for a in (xl, c, l, r, mf)],
                    mf.sum().item(),
                )
                print("ref quat", rq_.dtype, tuple(rq_.shape), rq_.stride())
            return fr, ft, fb, fq.clone()

        model.engine.pair_geometry = type(
            "W", (), {"__call__": lambda self, *a, mixed=mixed2: mixed(*a)}
        )()
        res["kernel " + what] = model(static, x, tid)[:, :L]
    res["kernel again"] = None
    res["kernel again"] = model(static, x, tid)[:, :L]
base = res["ref"]
for k, v in res.items():
    d = v - base
    print(
        f"{k:20s} vs ref: rms {d.square().mean().sqrt().item():.3e} max {d.abs().max().item():.3e}"
    )
