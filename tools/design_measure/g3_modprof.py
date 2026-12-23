# ruff: noqa: E501, T201
"""g3_modprof.py [B] [L] [PREC]: device time of one eager Genie 3 step by module (record_function ranges on every named module, nested kernels summed)."""
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from foldjet.design.genie3.backend import load_model
from foldjet.design.genie3.model import build_static
from foldjet.design.genie3.sampler import DDIMConfig, Run

B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
L = int(sys.argv[2]) if len(sys.argv) > 2 else 100
PREC = sys.argv[3] if len(sys.argv) > 3 else "bf16"
N = (L + 63) // 64 * 64
dev = torch.device("cuda")
model, _ = load_model(Path.home() / "kitenv/genie3/weights/pretrained/v1", dev, precision=PREC)
cfg = DDIMConfig()
static = build_static(model, [L] * B, N, dev)
draws = torch.randn(cfg.steps + 1, B, N, 3, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
draws[:, :, L:] = 0
run = Run(model, static, cfg, graph=False)
run.set_direction_scale([0.8] * B)
run._start(draws[0], draws[1:])
ctxs: dict[int, list] = {}


def mk(name):  # noqa: ANN001, ANN202
    def pre(mod, args):  # noqa: ANN001, ANN002, ANN202
        c = record_function("M:" + name)
        c.__enter__()
        ctxs.setdefault(id(mod), []).append(c)

    def post(mod, args, out):  # noqa: ANN001, ANN002, ANN202
        ctxs[id(mod)].pop().__exit__(None, None, None)

    return pre, post


for name, m in model.named_modules():
    depth = name.count(".")
    if name and (depth <= 2) and not name.startswith("engine"):
        pre, post = mk(name)
        m.register_forward_pre_hook(pre)
        m.register_forward_hook(post)
with torch.no_grad():
    for _ in range(3):
        run._body()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(3):
            run._body()
        torch.cuda.synchronize()
rows = [(e.key, getattr(e, "device_time_total", 0.0), e.count) for e in p.key_averages() if e.key.startswith("M:")]
tot = sum(t for k, t, c in rows if k.count(".") == 0 and k in ("M:latent", "M:structure"))
print(f"B={B} L={L} N={N} (device ms per step, nested sums; eager)")
for k, t, c in sorted(rows, key=lambda r: r[0]):
    print(f"M {t / 3e3:8.3f} ms calls/step={c / 3:5.1f} {k}")
