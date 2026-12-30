"""g3_ab.py [B] [L] [modes]: Genie 3 pair-stack precision modes, same process: accuracy of the denoiser output against float64 at states of a real trajectory,
the final structures (same noise) against each other and float64, and an alternating CUDA-graph A/B of the whole sample (>= 7 reps, cold + 2nd dropped)."""

import statistics
import sys
import time
from pathlib import Path

import torch

from foldjet.models.design.models.genie3.backend import load_model
from foldjet.models.design.models.genie3.model import build_static
from foldjet.models.design.models.genie3.sampler import DDIMConfig, Run

B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
L = int(sys.argv[2]) if len(sys.argv) > 2 else 100
modes = (sys.argv[3] if len(sys.argv) > 3 else "fp32,tf32,bf16").split("+")
N = (L + 63) // 64 * 64
dev = torch.device("cuda")
W = Path.home() / "kitenv/genie3/weights/pretrained/v1"
cfg = DDIMConfig()
g = torch.Generator(device=dev).manual_seed(0)
draws = torch.randn(cfg.steps + 1, B, N, 3, device=dev, generator=g)
draws[:, :, L:] = 0

models = {m: load_model(W, dev, precision=m[:4])[0] for m in modes}
for m in (
    modes
):  # suffix u: unfused stream; g: reference glue (mask multiply, sliced latent pair)
    models[m].engine.fused_stream = "u" not in m[4:]
    models[m].engine.fused_prologue = (
        "p" not in m[4:]
    )  # suffix p: the unfused pair prologue
    models[m].engine.fused_input = "i" not in m[4:]  # suffix i: the unfused pair input
    models[m].engine.reference_glue = "g" in m[4:]
runs = {
    m: Run(models[m], build_static(models[m], [L] * B, N, dev), cfg, graph=True)
    for m in modes
}
for r in runs.values():
    r.set_direction_scale([0.8] * B)

# --- float64 reference (pytorch statements, eager)
ref, _ = load_model(W, dev, precision="fp32", reference=True)
ref = ref.double()
torch.set_default_dtype(torch.float64)
ref_static = build_static(ref, [L] * B, N, dev)
ref_run = Run(ref, ref_static, cfg, graph=False)
ref_run.set_direction_scale([0.8] * B)
d64 = draws.double()
x64 = ref_run.sample(d64[0], d64[1:]).float()
torch.set_default_dtype(torch.float32)

# --- trajectory states from the fp32 eager run
base = models[modes[0]]
brun = Run(base, build_static(base, [L] * B, N, dev), cfg, graph=False)
brun.set_direction_scale([0.8] * B)
brun._start(draws[0], draws[1:])
states = []
with torch.no_grad():
    for k in range(cfg.steps):
        if k in (0, 25, 50, 75, 99):
            states.append((k, brun.x.clone(), brun.tab.timestep_index[k]))
        brun._body()
torch.set_default_dtype(torch.float64)
outs64 = {}
with torch.no_grad():
    for k, x, t in states:
        outs64[k] = ref(ref_static, x.double(), t)
torch.set_default_dtype(torch.float32)
mask = (torch.arange(N, device=dev) < L)[None, :, None].expand(B, -1, 3)
for m in modes:
    st = build_static(models[m], [L] * B, N, dev)
    errs = []
    with torch.no_grad():
        for k, x, t in states:
            o = models[m](st, x, t).double()
            d = (o - outs64[k])[mask]
            errs.append((d.square().mean().sqrt().item(), d.abs().max().item()))
    print(
        f"ACC {m}: denoiser output vs fp64 (rms/max in A) at steps 0/25/50/75/99: "
        + " ".join(f"{a:.2e}/{b:.2e}" for a, b in errs),
        flush=True,
    )

finals = {}
for m in modes:
    finals[m] = runs[m].sample(draws[0], draws[1:]).clone()


def geom(x):
    xs = x[:, :L]
    bond = (xs[:, 1:] - xs[:, :-1]).norm(dim=-1)
    dm = torch.cdist(xs, xs) + 1e4 * torch.eye(L, device=dev)
    near = dm.clone()
    for off in (1, 2):
        idx = torch.arange(L - off, device=dev)
        near[:, idx, idx + off] = 1e4
        near[:, idx + off, idx] = 1e4
    rg = (xs - xs.mean(1, keepdim=True)).square().sum(-1).mean(1).sqrt()
    return (
        bond.mean().item(),
        bond.std().item(),
        near.amin(dim=(1, 2)).mean().item(),
        rg.mean().item(),
    )


def rms(a, b):
    return (a[:, :L] - b[:, :L]).square().sum(-1).mean().sqrt().item()


print(
    f"GEOM fp64: bond mean/std {geom(x64)[0]:.3f}/{geom(x64)[1]:.3f} min nonbonded {geom(x64)[2]:.2f} Rg {geom(x64)[3]:.2f}"
)
for m in modes:
    gm = geom(finals[m])
    print(
        f"FINAL {m}: rms to fp64 {rms(finals[m], x64):.3f} A, to {modes[0]} {rms(finals[m], finals[modes[0]]):.3f} A; bond mean/std {gm[0]:.3f}/{gm[1]:.3f} min nonbonded {gm[2]:.2f} Rg {gm[3]:.2f}",
        flush=True,
    )

times = {m: [] for m in modes}
for _ in range(8):
    for m in modes:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        runs[m].sample(draws[0], draws[1:])
        torch.cuda.synchronize()
        times[m].append(time.perf_counter() - t0)
for m in modes:
    w = times[m][2:]
    print(
        f"AB {m}: warm median {statistics.median(w):.3f} s (min {min(w):.3f} max {max(w):.3f}, {len(w)} reps)  ratio vs {modes[0]} {statistics.median(times[modes[0]][2:]) / statistics.median(w):.3f}x",
        flush=True,
    )
