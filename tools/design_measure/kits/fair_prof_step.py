"""Profile one warm replayed design run (CUDA-graph step) of ``design hallucinate ef2inv``: torch profiler kernel table by family on design index PROF_DESIGN (default 1)."""

from __future__ import annotations

import collections
import json
import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet.models.design.hallucination import loop

_orig_run = loop.Hallucination.run
_n = [0]
TARGET = int(os.environ.get("PROF_DESIGN", "0"))


def timed(self, stages=None, **kw):
    torch.cuda.synchronize()
    steps = sum(s.iters for s in (stages or self.spec.stages) if s.kind == "gradient")
    if _n[0] == TARGET:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            out = _orig_run(self, stages, **kw)
            torch.cuda.synchronize()
        ev = [
            e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        fam: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
        for e in ev:
            f = fam[e.name[:110]]
            f[0] += 1
            f[1] += e.device_time_total / 1e3
        print(
            f"PROFTOT kernel_ms_total={sum(v[1] for v in fam.values()):.2f} steps={steps}",
            flush=True,
        )
        for k, v in sorted(fam.items(), key=lambda kv: -kv[1][1])[:80]:
            print(f"PROFK {v[1]:9.2f} ms  n={v[0]:7d}  {k}", flush=True)
        out_ = out
    else:
        t0 = time.perf_counter()
        out_ = _orig_run(self, stages, **kw)
        torch.cuda.synchronize()
        print(
            "K6RUN "
            + json.dumps(
                {
                    "design": _n[0],
                    "s_per_step": (time.perf_counter() - t0) / max(steps, 1),
                }
            ),
            flush=True,
        )
    _n[0] += 1
    return out_


loop.Hallucination.run = timed

from foldjet.cli import console

sys.exit(console())
