"""g3_flag_ab.py L [B] [REPS] ATTR[,ATTR2..]: same-process alternating A/B of the Genie 3 loop with the engine switches ``ATTR`` False (A) and True (B), and the accuracy of both against the fp32 model.

Every ATTR is an attribute of ``model.engine`` (``fused_rpa``, ...); the graph of each arm is captured with its switches set (the model reads them at trace time). The tight extent of the batch is used."""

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
ATTRS = sys.argv[4].replace("+", ",").split(",") if len(sys.argv) > 4 else ["fused_rpa"]
bucket = (L + 63) // 64 * 64
n = tight_extent(L, bucket, 10)
dev = torch.device("cuda")
W = Path.home() / "kitenv/genie3/weights/pretrained/v1"
model, _ = load_model(W, dev, precision="bf16")
ref, _ = load_model(W, dev, precision="fp32")
cfg = DDIMConfig()
g = torch.Generator(device=dev).manual_seed(0)
base = torch.randn(cfg.steps + 1, B, L, 3, device=dev, generator=g)
d = torch.zeros(cfg.steps + 1, B, n, 3, device=dev)
d[:, :, :L] = base


def mk(m, on, graph=True):
    for a in ATTRS:
        setattr(m.engine, a, on)
    run = Run(m, build_static(m, [L] * B, n, dev), cfg, graph=graph)
    run.set_direction_scale([0.8] * B)
    out = run.sample(d[0], d[1:])[:, :L]  # captures with the switches as set
    return run, out


print(
    f"L={L} B={B} bucket={bucket} n={n} switches {ATTRS}: A = False, B = True",
    flush=True,
)
ra, oa = mk(model, False)
rb, ob = mk(model, True)
times = {"A": [], "B": []}
for r in range(REPS + 2):
    for tag, run in (("A", ra), ("B", rb)) if r % 2 == 0 else (("B", rb), ("A", ra)):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = run.sample(d[0], d[1:])
        torch.cuda.synchronize()
        times[tag].append(time.perf_counter() - t)
        (oa if tag == "A" else ob).copy_(out[:, :L])
for tag in "AB":
    w = times[tag][2:]
    print(
        f"{tag} reps {['%.4f' % t for t in w]} median {statistics.median(w):.4f} min {min(w):.4f} max {max(w):.4f} spread {(max(w) - min(w)) / statistics.median(w) * 100:.2f}%"
    )
print(
    f"speedup A/B median {statistics.median(times['A'][2:]) / statistics.median(times['B'][2:]):.3f}x  (min/min {min(times['A'][2:]) / min(times['B'][2:]):.3f}x)"
)
rr, _ = mk(ref, False, graph=False)
with torch.no_grad():
    rr.set_direction_scale([0.8] * B)
    o_ref = rr.sample(d[0], d[1:])[:, :L]
for tag, o in (("A", oa), ("B", ob)):
    e = o - o_ref
    print(
        f"{tag} vs fp32 model: rms {e.square().mean().sqrt().item():.4e} max {e.abs().max().item():.4e} (coords rms {o_ref.square().mean().sqrt().item():.2f})"
    )
e = oa - ob
print(
    f"A vs B: rms {e.square().mean().sqrt().item():.4e} max {e.abs().max().item():.4e}"
)
# sampling statistics of the 100-step result: radius of gyration and consecutive CA distance
for tag, o in (("A", oa), ("B", ob), ("fp32", o_ref)):
    c = o - o.mean(1, keepdim=True)
    rg = c.square().sum(-1).mean(1).sqrt()
    dd = (o[:, 1:] - o[:, :-1]).norm(dim=-1)
    print(
        f"stats {tag}: Rg mean {rg.mean().item():.3f} std {rg.std().item():.3f}  CA-CA mean {dd.mean().item():.4f} std {dd.std().item():.4f}"
    )
# single model evaluations (eager, no sampling chaos): the denoiser's output at noised copies of the fp32 sample, switches off / on / the fp32 model
print(
    "single forward (eager): rms / max of |out - out_fp32| for A, B and |A - B|; the bf16 model's own error is the yardstick"
)
static = build_static(model, [L] * B, n, dev)
static_ref = build_static(ref, [L] * B, n, dev)
gen = torch.Generator(device=dev).manual_seed(5)
xs = torch.zeros(B, n, 3, device=dev)
xs[:, :L] = o_ref
eps = torch.randn(B, n, 3, device=dev, generator=gen)
eps[:, L:] = 0
for a_, b_, ti in (
    (0.3, 0.95, 900),
    (0.7, 0.7, 500),
    (0.95, 0.3, 100),
    (1.0, 0.02, 10),
):
    x = a_ * xs + b_ * eps
    tid = torch.tensor(ti, device=dev)
    with torch.no_grad():
        for a in ATTRS:
            setattr(model.engine, a, False)
        out_a = model(static, x, tid)[:, :L]
        for a in ATTRS:
            setattr(model.engine, a, True)
        out_b = model(static, x, tid)[:, :L]
        out_r = ref(static_ref, x, tid)[:, :L]
    ea, eb, eab = out_a - out_r, out_b - out_r, out_a - out_b
    print(
        f"t={ti:4d}: A-fp32 rms {ea.square().mean().sqrt().item():.3e} max {ea.abs().max().item():.3e} | B-fp32 rms {eb.square().mean().sqrt().item():.3e} max {eb.abs().max().item():.3e} | A-B rms {eab.square().mean().sqrt().item():.3e} max {eab.abs().max().item():.3e}"
    )
print(
    "per-design consecutive CA distance (std over the chain): A / B / fp32 and min..max over the batch"
)
for tag, o in (("A", oa), ("B", ob), ("fp32", o_ref)):
    dd = (o[:, 1:] - o[:, :-1]).norm(dim=-1)
    print(
        f"{tag}: per-design std {[round(v, 3) for v in dd.std(1).tolist()]}  min {dd.min().item():.3f} max {dd.max().item():.3f}"
    )
