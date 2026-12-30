"""g3_gemm.py [B] [L] [PRECISION]: the matrix multiplications of one Genie 3 step by shape (torch profiler, graph off): aten::mm / addmm / bmm / linear with their
input shapes, call count per step and device time per step, and the kernel each one launched (to see which are fp32 SIMT GEMMs)."""

import collections
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet.models.design.models.genie3.backend import load_model
from foldjet.models.design.models.genie3.model import build_static
from foldjet.models.design.models.genie3.sampler import DDIMConfig, Run

B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
L = int(sys.argv[2]) if len(sys.argv) > 2 else 100
PREC = sys.argv[3] if len(sys.argv) > 3 else "bf16"
N = (L + 63) // 64 * 64
dev = torch.device("cuda")
model, _ = load_model(
    Path.home() / "kitenv/genie3/weights/pretrained/v1", dev, precision=PREC
)
cfg = DDIMConfig()
run = Run(model, build_static(model, [L] * B, N, dev), cfg, graph=False)
run.set_direction_scale([0.8] * B)
g = torch.Generator(device=dev).manual_seed(0)
draws = torch.randn(cfg.steps + 1, B, N, 3, device=dev, generator=g)
draws[:, :, L:] = 0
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
dv = lambda e: getattr(e, "self_device_time_total", 0.0)
kern = collections.defaultdict(float)
for e in p.key_averages():
    if dv(e) > 0 and (
        "gemm" in e.key
        or "cutlass" in e.key
        or "nvjet" in e.key
        or "xmma" in e.key
        or "sgemm" in e.key
    ):
        kern[e.key[:110]] += dv(e)
print("GEMM KERNELS (ms per step):")
for k, t in sorted(kern.items(), key=lambda x: -x[1])[:20]:
    print(f"  {t / 5e3:7.3f} {k}")
rows = [
    (e.key, str(e.input_shapes)[:110], getattr(e, "device_time_total", 0.0), e.count)
    for e in p.key_averages(group_by_input_shape=True)
    if e.key in ("aten::mm", "aten::addmm", "aten::bmm", "aten::linear")
    and getattr(e, "device_time_total", 0.0) > 0
]
print("OPS (device ms per step, calls per step):")
for k, s, t, c in sorted(rows, key=lambda r: -r[2])[:30]:
    print(f"  {t / 5e3:7.3f} ms n={c / 5:5.1f} {k:12s} {s}")
