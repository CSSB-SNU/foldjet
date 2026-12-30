"""FoldJet Mosaic arm of fair_mosaic.py: ``design hallucinate mosaic`` with (a) the pair-stack/activation dtype switchable (bf16 default, fp32) and
(b) every design's ``Hallucination.run`` timed between two ``cuda.synchronize`` calls (graph capture is a separate phase and is not inside it).
Prints one ``K6RUN {...}`` line per design; ``steps`` = gradient steps of that design's schedule."""

from __future__ import annotations

import functools
import json
import os
import sys
import time

import torch

from foldjet.models.design.hallucination import loop, targets

DTYPE = {"bf16": torch.bfloat16, "fp32": torch.float32}[
    os.environ.get("K6_ACT", "bf16")
]
_orig_setup = targets.mosaic_setup
targets.mosaic_setup = functools.partial(
    _orig_setup, activation=DTYPE
)  # runner reaches it through the module attribute

_orig_run = loop.Hallucination.run
_n = [0]


def timed(self, stages=None, **kw):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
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
                "act": os.environ.get("K6_ACT", "bf16"),
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            }
        ),
        flush=True,
    )
    _n[0] += 1
    return out


loop.Hallucination.run = timed

from foldjet.cli import console

sys.exit(console())
