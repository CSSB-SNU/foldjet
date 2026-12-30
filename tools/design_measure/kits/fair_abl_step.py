"""Ablation timing of ``design hallucinate ef2inv`` under the CUDA graph: ABL = comma list of nopppl, nolm (ESM-C pair frozen after its first eager call)."""

from __future__ import annotations

import json
import os
import sys
import time

import torch

from foldjet.models.design.hallucination import ef2inv, ef2inv_device, loop

ABL = set(filter(None, os.environ.get("ABL", "").split(",")))
if "nopppl" in ABL:
    ef2inv.pseudo_perplexity_gradient = lambda *a, **k: None
if "nolm" in ABL:
    _lp = ef2inv_device.DeviceComplex.lm_pair
    _keep: dict[str, object] = {}

    def lm_pair(self, index, **kw):
        if "v" not in _keep or (
            not torch.cuda.is_current_stream_capturing() and "frozen" not in _keep
        ):
            _keep["v"] = _lp(self, index, **kw)
            if not torch.cuda.is_current_stream_capturing():
                _keep["n"] = _keep.get("n", 0) + 1
                if _keep["n"] > 2:
                    _keep["frozen"] = 1
        return _keep["v"]

    ef2inv_device.DeviceComplex.lm_pair = lm_pair

_orig_run = loop.Hallucination.run


def timed(self, stages=None, **kw):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = _orig_run(self, stages, **kw)
    torch.cuda.synchronize()
    steps = sum(s.iters for s in (stages or self.spec.stages) if s.kind == "gradient")
    print(
        "K6RUN "
        + json.dumps(
            {
                "abl": sorted(ABL),
                "s_per_step": (time.perf_counter() - t0) / max(steps, 1),
            }
        ),
        flush=True,
    )
    return out


loop.Hallucination.run = timed
from foldjet.cli import console

sys.exit(console())
