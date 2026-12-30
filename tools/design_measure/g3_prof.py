"""g3_prof.py census|time [B] [L]: Genie 3 step census (torch profiler, graph off) or CUDA-graph timing of the whole sample."""

import collections
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet.models.design.models.genie3.backend import load_model
from foldjet.models.design.models.genie3.model import build_static
from foldjet.models.design.models.genie3.sampler import DDIMConfig, Run

mode = sys.argv[1]
B = int(sys.argv[2]) if len(sys.argv) > 2 else 16
L = int(sys.argv[3]) if len(sys.argv) > 3 else 100
N = (L + 63) // 64 * 64
PREC = sys.argv[4] if len(sys.argv) > 4 else "bf16"
dev = torch.device("cuda")
W = Path.home() / "kitenv/genie3/weights/pretrained/v1"
model, _ = load_model(W, dev, precision=PREC)
print(
    "backends",
    model.engine.backends(),
    "matmul precision",
    torch.get_float32_matmul_precision(),
    flush=True,
)
cfg = DDIMConfig()
static = build_static(model, [L] * B, N, dev)
g = torch.Generator(device=dev).manual_seed(0)
draws = torch.randn(cfg.steps + 1, B, N, 3, device=dev, generator=g)
draws[:, :, L:] = 0

if mode == "census":
    run = Run(model, static, cfg, graph=False)
    run.set_direction_scale([0.8] * B)
    run._start(draws[0], draws[1:])
    with torch.no_grad():
        for _ in range(3):
            run._body()
        torch.cuda.synchronize()
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True
        ) as p:
            for _ in range(5):
                run._body()
            torch.cuda.synchronize()
    ka = p.key_averages(group_by_input_shape=True)
    dv = lambda e: getattr(e, "self_device_time_total", 0.0)
    kern = collections.defaultdict(float)
    tot = 0.0
    for e in p.key_averages():
        if dv(e) > 0:
            kern[e.key] += dv(e)
            tot += dv(e)
    print(f"CENSUS total device {tot / 5e3:.2f} ms/step")
    for k, t in sorted(kern.items(), key=lambda x: -x[1])[:40]:
        print(f"K {t / 5e3:8.3f} ms {100 * t / tot:5.1f}% {k[:120]}")
    rows = [
        (e.key, str(e.input_shapes)[:90], getattr(e, "device_time_total", 0.0), e.count)
        for e in ka
        if not e.key.startswith("cuda") and getattr(e, "device_time_total", 0.0) > 0
    ]
    print("OPS by total device time (nested, aten):")
    for k, s, t, c in sorted(rows, key=lambda r: -r[2])[:45]:
        print(f"O {t / 5e3:8.3f} ms n/step={c / 5:5.1f} {k[:40]:40s} {s}")
else:
    run = Run(model, static, cfg, graph=True)
    run.set_direction_scale([0.8] * B)
    ts = []
    out = None
    for r in range(8):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = run.sample(draws[0], draws[1:])
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    w = ts[2:]
    print(
        f"TIME reps {['%.3f' % t for t in ts]} warm median {statistics.median(w):.3f} s min {min(w):.3f} max {max(w):.3f}"
    )
