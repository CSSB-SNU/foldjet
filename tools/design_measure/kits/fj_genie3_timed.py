"""FoldJet Genie 3 with per-call timers: runs ``foldjet design generate genie3 ...`` (argv after the script name) in this process.

``NativeGenie3Backend.sample_batch`` (featurise + noise draws + captured DDIM loop + read-back) and ``Run.sample`` (the captured loop alone) are wrapped with
``torch.cuda.synchronize`` timers; the list of calls goes to ``$FAIR_TIMES_JSON`` at exit. Nothing else is changed. Start it with the FoldJet python.
"""

from __future__ import annotations

import atexit
import json
import os
import sys
import time

import torch

from foldjet.models.design.models.genie3 import backend as be
from foldjet.models.design.models.genie3 import sampler as sm

CALLS: list[dict] = []


def _sync() -> None:
    torch.cuda.synchronize()


_orig_run = sm.Run.sample
_orig_batch = be.NativeGenie3Backend.sample_batch


def run_sample(self, x_init, noise):
    _sync()
    t = time.perf_counter()
    out = _orig_run(self, x_init, noise)
    _sync()
    CALLS.append(
        {
            "kind": "loop",
            "s": time.perf_counter() - t,
            "B": int(x_init.shape[0]),
            "N": int(x_init.shape[1]),
            "precision": self.model.engine.precision,
        }
    )
    return out


def sample_batch(self, task, **kw):
    _sync()
    t = time.perf_counter()
    out = _orig_batch(self, task, **kw)
    _sync()
    CALLS.append({"kind": "batch", "s": time.perf_counter() - t})
    return out


sm.Run.sample = run_sample
be.NativeGenie3Backend.sample_batch = sample_batch
atexit.register(
    lambda: open(os.environ["FAIR_TIMES_JSON"], "w").write(json.dumps(CALLS))
)

from foldjet.cli import console

sys.argv = ["foldjet", *sys.argv[1:]]
raise SystemExit(console())
