"""kprof.py ARGS...: run the foldjet CLI under torch.profiler (CUDA kernels incl. graph
replays), print a kernel census at exit.
env KPROF_TOP (default 60)."""

import atexit
import collections
import os
import sys

import torch
from torch.profiler import ProfilerActivity, profile

p = profile(activities=[ProfilerActivity.CUDA])
p.__enter__()


def done():
    torch.cuda.synchronize()
    p.__exit__(None, None, None)
    rows = []
    for e in p.key_averages():
        dev = getattr(
            e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0)
        )
        if dev > 0:
            rows.append((e.key, dev / 1e3, e.count))
    tot = sum(r[1] for r in rows)

    def fam(n):
        l = n.lower()
        for k, f in (
            ("triton", "TRITON"),
            ("at::native", "ATEN"),
            ("nvjet", "gemm-nvjet"),
            ("cutlass", "cutlass"),
            ("gemm", "gemm"),
            ("cudnn", "cudnn"),
            ("conv", "conv"),
            ("memcpy", "memcpy"),
            ("memset", "memset"),
        ):
            if k in l:
                return f
        return "ENGINE/custom"

    fa = collections.defaultdict(float)
    for n, t, c in rows:
        fa[fam(n)] += t
    print(f"KPROF total device {tot:.1f} ms")
    for f, t in sorted(fa.items(), key=lambda x: -x[1]):
        print(f"KPROF family {f:16s} {t:9.1f} ms {100 * t / tot:5.1f} %")
    for n, t, c in sorted(rows, key=lambda r: -r[1])[
        : int(os.environ.get("KPROF_TOP", "60"))
    ]:
        print(
            f"KPROF {t:9.2f} ms {100 * t / tot:5.1f} % n={c:7d} "
            f"avg={1e3 * t / c:8.1f} us {n[:140]}"
        )


atexit.register(done)
sys.argv = ["foldjet"] + sys.argv[1:]
from foldjet.cli import console

try:
    sys.exit(console())
finally:
    pass
