"""g3_pre.py [B] [L]: device time of the Genie 3 step's pair input (the template term, the broadcast sum, the pair mask, the pad: everything between the frames and the first
latent block) against the whole step, eager kernels, torch profiler (graph off), and the bytes it moves."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from foldjet.design.models.genie3.backend import load_model
from foldjet.design.models.genie3.model import build_static
from foldjet.design.models.genie3.sampler import DDIMConfig, Run

B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
L = int(sys.argv[2]) if len(sys.argv) > 2 else 100
N = (L + 63) // 64 * 64
dev = torch.device("cuda")
model, _ = load_model(
    Path.home() / "kitenv/genie3/weights/pretrained/v1", dev, precision="bf16"
)
cfg = DDIMConfig()
static = build_static(model, [L] * B, N, dev)
run = Run(model, static, cfg, graph=False)
run.set_direction_scale([0.8] * B)
x = torch.randn(B, N, 3, device=dev) * 10
x[:, L:] = 0
ti = torch.tensor([3], device=dev)


def pre() -> torch.Tensor:
    net = model
    mask = static.token_mask
    mf = mask.to(x.dtype)
    rots, trans = net.frames(x, static)
    s0 = (static.single + net.ts_table.index_select(0, ti.reshape(1))[0]) * mf[
        ..., None
    ]
    zi, zj = net.linear_zi(s0), net.linear_zj(s0)
    z = (
        zi[:, :, None, :]
        + zj[:, None, :, :]
        + static.pair
        + net._template(trans, rots, static)
    )
    z = z * static.pair_mask[..., None]
    return F.pad(z, (0, 0, cfg_global, tail, cfg_global, tail))


cfg_global = model.cfg.n_global
tail = -(cfg_global + N) % 16
with torch.no_grad():
    for _ in range(3):
        pre()
        model(static, x, ti)
    torch.cuda.synchronize()
    for name, fn in (("pair input", pre), ("whole step", lambda: model(static, x, ti))):
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
        dev_us = sum(e.self_device_time_total for e in p.key_averages())
        print(f"{name}: {dev_us / 5e3:.3f} ms of device kernels per call")
