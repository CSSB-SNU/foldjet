"""g3_rpa_gate_ab.py B REPS L[+L..]: same-process alternating CUDA-graph A/B of the Genie 3 sampling loop, the engine's fused ReducedPairAttention
(B) against the torch statements (A; ``engine.fused_rpa`` False), per length. Each arm's graph is captured with its switch set (the model
reads it at trace time). cold + 2nd rep dropped. Also prints the max |A - B| of the final structures (same noise)."""

import statistics
import sys
import time
from pathlib import Path

import torch

from foldjet.design.models.genie3.backend import load_model, tight_extent
from foldjet.design.models.genie3.model import build_static
from foldjet.design.models.genie3.sampler import DDIMConfig, Run

B, REPS = int(sys.argv[1]), int(sys.argv[2])
LS = [int(x) for x in sys.argv[3].split("+")]
dev = torch.device("cuda")
model, _ = load_model(
    Path.home() / "kitenv/genie3/weights/pretrained/v1", dev, precision="bf16"
)
cfg = DDIMConfig()
for L in LS:
    n = tight_extent(L, (L + 63) // 64 * 64, 10)
    g = torch.Generator(device=dev).manual_seed(0)
    d = torch.zeros(cfg.steps + 1, B, n, 3, device=dev)
    d[:, :, :L] = torch.randn(cfg.steps + 1, B, L, 3, device=dev, generator=g)
    runs, outs = {}, {}
    for tag, on in (("A", False), ("B", True)):
        model.engine.fused_rpa = on
        run = Run(model, build_static(model, [L] * B, n, dev), cfg, graph=True)
        run.set_direction_scale([0.8] * B)
        outs[tag] = run.sample(d[0], d[1:])[:, :L].clone()
        runs[tag] = run
    times = {"A": [], "B": []}
    for r in range(REPS + 2):
        for tag in ("A", "B") if r % 2 == 0 else ("B", "A"):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = runs[tag].sample(d[0], d[1:])
            torch.cuda.synchronize()
            times[tag].append(time.perf_counter() - t)
            outs[tag] = out[:, :L].clone()
    w = {k: v[2:] for k, v in times.items()}
    e = outs["A"] - outs["B"]
    print(
        f"L={L} B={B} n_extent={n} (+10 global): A torch {statistics.median(w['A']) * 1000:.1f} ms [{min(w['A']) * 1000:.1f}..{max(w['A']) * 1000:.1f}]  "
        f"B fused {statistics.median(w['B']) * 1000:.1f} ms [{min(w['B']) * 1000:.1f}..{max(w['B']) * 1000:.1f}]  A/B {statistics.median(w['A']) / statistics.median(w['B']):.3f}x  reps {REPS}  A-B rms {e.square().mean().sqrt().item():.3e} max {e.abs().max().item():.3e}",
        flush=True,
    )
    del runs
    torch.cuda.empty_cache()
