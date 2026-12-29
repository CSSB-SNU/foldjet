"""g3_kprof.py [B] [L] [PREC]: kernel table of ONE captured Genie 3 step (graph replay under the profiler): per-kernel and per-family device time, and the idle gaps between kernels."""

import collections
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet.design.models.genie3.backend import load_model
from foldjet.design.models.genie3.model import build_static
from foldjet.design.models.genie3.sampler import DDIMConfig, Run

B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
L = int(sys.argv[2]) if len(sys.argv) > 2 else 100
PREC = sys.argv[3] if len(sys.argv) > 3 else "bf16"
N = (L + 63) // 64 * 64
if __import__("os").environ.get("TIGHT"):
    from foldjet.design.models.genie3.backend import tight_extent

    N = tight_extent(L, N, 10)
dev = torch.device("cuda")
model, _ = load_model(
    Path.home() / "kitenv/genie3/weights/pretrained/v1", dev, precision=PREC
)
cfg = DDIMConfig()
static = build_static(model, [L] * B, N, dev)
g = torch.Generator(device=dev).manual_seed(0)
draws = torch.randn(cfg.steps + 1, B, N, 3, device=dev, generator=g)
draws[:, :, L:] = 0
run = Run(model, static, cfg, graph=True)
run.set_direction_scale([0.8] * B)
run.sample(draws[0], draws[1:])
torch.cuda.synchronize()
STEPS = 10
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
    run.loop.settle(lambda: run._start(draws[0], draws[1:]))
    run.loop.run(STEPS)
    torch.cuda.synchronize()
ks = []
for e in p.events():
    if (
        e.device_type == torch.autograd.DeviceType.CUDA
        and e.time_range.end > e.time_range.start
        and "Memcpy" not in e.name
        and "Memset" not in e.name
    ):
        ks.append((e.time_range.start, e.time_range.end, e.name))
ks.sort()
tot = sum(b - a for a, b, _ in ks)
span = ks[-1][1] - ks[0][0]
gap = 0.0
for i in range(1, len(ks)):
    gap += max(0.0, ks[i][0] - ks[i - 1][1])
print(
    f"B={B} L={L} N={N} kernels/step={len(ks) / STEPS:.0f} busy {tot / STEPS / 1e3:.3f} ms/step span {span / STEPS / 1e3:.3f} ms/step gaps {gap / STEPS / 1e3:.3f} ms/step ({100 * gap / span:.1f}%)"
)
FAM = [
    ("trimul", "trimul"),
    ("tmn_", "trimul"),
    ("transition_af2", "pair-transition"),
    ("af2_gemm", "pair-transition/gemm"),
    ("stream_add", "stream-add"),
    ("pair_prologue", "pair-prologue"),
    ("pair_input", "pair-input"),
    ("IPAFused", "IPA-struct"),
    ("ln_fwd", "layernorm"),
    ("xmma_gemm", "fp32-gemm"),
    ("nvjet", "fp32-gemm"),
    ("gemm", "gemm"),
    ("fwd_kernel", "reduced-IPA-attn"),
    ("pairagg", "reduced-IPA-attn"),
    ("rowdot", "reduced-IPA-attn"),
    ("logits_k", "reduced-IPA-attn"),
    ("headgemm", "reduced-IPA-attn"),
    ("elementwise", "elementwise"),
    ("reduce", "reduce"),
    ("cat", "elementwise"),
    ("copy", "elementwise"),
]
fam = collections.defaultdict(float)
cnt = collections.defaultdict(int)
per = collections.defaultdict(float)
pc = collections.defaultdict(int)
for a, b, n in ks:
    f = next((v for k, v in FAM if k in n), "other")
    fam[f] += b - a
    cnt[f] += 1
    per[n] += b - a
    pc[n] += 1
print("FAMILY")
for f, t in sorted(fam.items(), key=lambda x: -x[1]):
    print(
        f"F {t / STEPS / 1e3:8.3f} ms {100 * t / tot:5.1f}% n/step={cnt[f] / STEPS:6.1f} {f}"
    )
print("KERNELS")
for n, t in sorted(per.items(), key=lambda x: -x[1])[:35]:
    print(
        f"K {t / STEPS / 1e3:8.3f} ms n/step={pc[n] / STEPS:5.1f} avg {t / pc[n]:7.1f} us {n[:110]}"
    )
import os

if os.environ.get("ORDER"):
    per_step = len(ks) // STEPS
    print(
        "ORDER (first step after the first, kernel index, dur us, gap-before us, name)"
    )
    base = per_step * 2
    for i in range(base, base + per_step):
        a, b, n = ks[i]
        print(f"O {i - base:4d} {b - a:8.1f} {a - ks[i - 1][1]:7.1f} {n[:100]}")
