"""cmd_kernels.py MODULE:CLASS.METHOD NTH ARGS...: ``foldjet ARGS`` where the NTH call (1-based) of MODULE.CLASS.METHOD runs under torch.profiler
(CUDA kernels; earlier calls warm everything, graphs included); prints that call's kernels grouped by name (count, device time, share, average)
and the call's wall time. env CK_TOP (50). The command then exits after the call (the output is not kept)."""

import importlib
import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

TOP = int(os.environ.get("CK_TOP", "50"))
target, nth = sys.argv[1], int(sys.argv[2])
modname, rest = target.split(":")
clsname, meth = rest.split(".")
cls = getattr(importlib.import_module(modname), clsname)
orig = getattr(cls, meth)
calls = [0]


def wrapped(self, *a, **k):
    calls[0] += 1
    if calls[0] != nth:
        return orig(self, *a, **k)
    torch.cuda.synchronize()
    t0 = time.time()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        orig(self, *a, **k)
        torch.cuda.synchronize()
    wall = time.time() - t0
    agg = {}
    tot = 0.0
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        d = agg.setdefault(e.name[:120], [0, 0.0])
        d[0] += 1
        d[1] += e.device_time
        tot += e.device_time
    print(
        f"CK call {nth} wall {wall:.3f} s, kernel time {tot / 1e6:.3f} s, {sum(v[0] for v in agg.values())} kernels",
        flush=True,
    )
    for name, (c, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:TOP]:
        print(
            f"CK {t / 1e3:10.2f} ms {100 * t / tot:5.1f}% n={c:7d} avg {t / c:8.1f} us {name}",
            flush=True,
        )
    os._exit(0)


setattr(cls, meth, wrapped)
sys.argv = ["foldjet", *sys.argv[3:]]
from foldjet.cli import console

sys.exit(console())
