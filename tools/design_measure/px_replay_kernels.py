# ruff: noqa
"""px_replay_kernels.py ARGS...: the real ``design generate pxdesign -- infer`` command; at the first CUDA-graph capture of the sampler step, replays
the captured graph under torch.profiler (CUDA kernels only) and prints the kernels one replay runs, grouped by name: count and device time per
replay, plus the graph's wall time per replay. env RK_REPLAYS (default 5), RK_TOP (default 60). Then exits."""

import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet.design.pxdesign import core

REPLAYS = int(os.environ.get("RK_REPLAYS", "5"))
TOP = int(os.environ.get("RK_TOP", "60"))
orig_capture = core._GraphedStep._capture  # noqa: SLF001


def cap(self, varying, run):  # noqa: ANN001, ANN202
    ok = orig_capture(self, varying, run)
    if not ok:
        return ok
    torch.cuda.synchronize()
    g = self.graph
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(20):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    wall = a.elapsed_time(b) / 20 * 1e3
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(REPLAYS):
            g.replay()
        torch.cuda.synchronize()
    agg: dict[str, list] = {}
    tot = 0.0
    nk = 0
    for e in p.events():
        if e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        d = agg.setdefault(e.name[:110], [0, 0.0])
        d[0] += 1
        d[1] += e.device_time
        tot += e.device_time
        nk += 1
    print(f"RK graph wall {wall:.1f} us/replay; kernel time {tot / REPLAYS:.1f} us/replay; {nk / REPLAYS:.0f} kernels/replay", flush=True)
    for name, (c, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:TOP]:
        print(f"RK {t / REPLAYS:9.1f} us {100 * t / tot:5.1f}% n={c / REPLAYS:6.1f} {name}", flush=True)
    os._exit(0)


core._GraphedStep._capture = cap  # noqa: SLF001
sys.argv = ["foldjet", *sys.argv[1:]]
from foldjet.cli import console  # noqa: E402

sys.exit(console())
