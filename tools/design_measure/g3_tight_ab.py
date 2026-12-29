"""g3_tight_ab.py L [B] [REPS]: same-process alternating A/B of the Genie 3 loop at the 16-row tight extent (A, the previous quantum) and the 8-row tight extent (B), and the accuracy of both against the fp32 model."""

import statistics
import sys
import time
from pathlib import Path

import torch

from foldjet.design.models.genie3.backend import load_model, tight_extent
from foldjet.design.models.genie3.model import build_static
from foldjet.design.models.genie3.sampler import DDIMConfig, Run

L = int(sys.argv[1])
B = int(sys.argv[2]) if len(sys.argv) > 2 else 16
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 7
bucket = (L + 63) // 64 * 64
tight = tight_extent(L, bucket, 10)
old = tight_extent(L, bucket, 10, 16)
dev = torch.device("cuda")
W = Path.home() / "kitenv/genie3/weights/pretrained/v1"
model, _ = load_model(W, dev, precision="bf16")
ref, _ = load_model(W, dev, precision="fp32")
cfg = DDIMConfig()
g = torch.Generator(device=dev).manual_seed(0)
base = torch.randn(cfg.steps + 1, B, L, 3, device=dev, generator=g)


def mk(m, n, graph=True):
    run = Run(m, build_static(m, [L] * B, n, dev), cfg, graph=graph)
    run.set_direction_scale([0.8] * B)
    d = torch.zeros(cfg.steps + 1, B, n, 3, device=dev)
    d[:, :, :L] = base
    return run, d


print(
    f"L={L} B={B} bucket={bucket} tight={tight} (A = 16-row extent {old})", flush=True
)
ra, da = mk(model, old)
rb, db = mk(model, tight)
rr, dr = mk(ref, old, graph=False)
outs = {}
times = {"A": [], "B": []}
for r in range(REPS + 2):
    for tag, run, d in (
        (("A", ra, da), ("B", rb, db)) if r % 2 == 0 else (("B", rb, db), ("A", ra, da))
    ):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = run.sample(d[0], d[1:])
        torch.cuda.synchronize()
        times[tag].append(time.perf_counter() - t)
        outs[tag] = out[:, :L]
for tag in "AB":
    w = times[tag][2:]
    print(
        f"{tag} reps {['%.4f' % t for t in w]} median {statistics.median(w):.4f} min {min(w):.4f} max {max(w):.4f} spread {(max(w) - min(w)) / statistics.median(w) * 100:.2f}%"
    )
print(
    f"speedup A/B median {statistics.median(times['A'][2:]) / statistics.median(times['B'][2:]):.3f}x"
)
with torch.no_grad():
    rr.set_direction_scale([0.8] * B)
    o_ref = rr.sample(dr[0], dr[1:])[:, :L]
for tag in "AB":
    e = outs[tag] - o_ref
    print(
        f"{tag} vs fp32 model: rms {e.square().mean().sqrt().item():.4e} A max {e.abs().max().item():.4e} (coords rms {o_ref.square().mean().sqrt().item():.2f})"
    )
e = outs["A"] - outs["B"]
print(
    f"A vs B: rms {e.square().mean().sqrt().item():.4e} max {e.abs().max().item():.4e}"
)
