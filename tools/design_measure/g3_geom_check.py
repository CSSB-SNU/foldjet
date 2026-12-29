"""g3_geom_check.py L [B]: the engine's PairGeometry (cuda) against the model's own frames / distance_bins / pair_quaternion on noised Genie 3 samples (mismatch counts and differences)."""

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
for scale, noise in ((11.0, 0.0), (11.0, 5.0), (3.0, 11.0), (0.0, 1.0), (11.0, 3.0)):
    x = torch.zeros(B, n, 3, device=dev)
    x[:, :L] = torch.cumsum(
        torch.randn(B, L, 3, device=dev, generator=gen), 1
    ) * 2.2 * (scale / 11.0) + noise * torch.randn(B, L, 3, device=dev, generator=gen)
    mf = static.token_mask.float()
    rots, trans = model.frames(x, static)
    bins = distance_bins(trans, 0.0, 32.0, 65)
    quat = pair_quaternion(rots, legacy=False, sign="canonical")
    fr, ft, fb, fq = model.engine.pair_geometry(
        x, static.frame_c, static.frame_l, static.frame_r, mf
    )
    pm = static.pair_mask > 0
    nb = ((fb != bins) & pm).sum().item()
    dq = ((fq - quat).abs().amax(-1) * pm).amax().item()
    nq = (((fq - quat).abs().amax(-1) > 1e-3) & pm).sum().item()
    bad = ((fq - quat).abs().amax(-1) > 1e-3) & pm
    if bad.any():
        idx = bad.nonzero()[:3]
        for b_, i_, j_ in idx.tolist():
            print(
                "   ",
                (b_, i_, j_),
                "kernel",
                fq[b_, i_, j_].tolist(),
                "ref",
                quat[b_, i_, j_].tolist(),
                "tokens i",
                fr[b_, i_].flatten().tolist(),
                "j",
                fr[b_, j_].flatten().tolist(),
            )
    print(
        f"scale {scale} noise {noise}: rots max diff {(fr - rots).abs().max().item():.2e} trans {(ft - trans).abs().max().item():.2e} bins mismatches (valid pairs) {nb}/{pm.sum().item()} quat max diff {dq:.2e} (> 1e-3: {nq})"
    )
