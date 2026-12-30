"""FoldJet ef2inv arm of fair_ef2inv.py: ``design hallucinate ef2inv`` with every ``Hallucination.run`` timed between two cuda.synchronize calls (K6RUN lines)."""

from __future__ import annotations

import json
import sys
import time

import torch

from foldjet.models.design.hallucination import loop

_orig_run = loop.Hallucination.run
_n = [0]


def timed(self, stages=None, **kw):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = _orig_run(self, stages, **kw)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    steps = sum(s.iters for s in (stages or self.spec.stages) if s.kind == "gradient")
    print(
        "K6RUN "
        + json.dumps(
            {
                "design": _n[0],
                "run_s": dt,
                "steps": steps,
                "s_per_step": dt / max(steps, 1),
                "model": "ef2inv",
            }
        ),
        flush=True,
    )
    _n[0] += 1
    return out


loop.Hallucination.run = timed

from foldjet.cli import console

sys.exit(console())
